import hashlib
import json
import uuid
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.deps import get_current_user_id
from app.core.errors import ModelNotReadyError
from app.database.session import get_db
from app.ml.anomaly import detect_anomalies
from app.ml.classifier import FAMILY_MAP, predict_modulation
from app.models.orm import SignalRecord
from app.models.schemas import AnomalyResult, ClassificationResult, SignalMeta
from app.services import signal_store

router = APIRouter(tags=["ml"])


@router.post(
    "/signals/{signal_id}/classify",
    response_model=ClassificationResult,
    summary="Classify modulation of a stored signal",
)
def classify_signal(
    signal_id: str,
    model: Literal[
        "random_forest", "svm", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"
    ] = Query(default="random_forest"),
    profile: Literal[
        "radioml", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion", "legacy_synthetic"
    ] = Query(default="radioml"),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> ClassificationResult:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    return predict_modulation(
        iq=iq, fs=rec.sample_rate_hz, model_name=model, profile=profile
    )


@router.post(
    "/signals/{signal_id}/detect-anomalies",
    response_model=AnomalyResult,
    summary="Run Isolation Forest anomaly detection on a stored signal",
)
def detect_signal_anomalies(
    signal_id: str,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> AnomalyResult:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    return detect_anomalies(iq=iq, fs=rec.sample_rate_hz)


@router.get(
    "/models/metrics",
    summary="Get stored ML evaluation metrics",
)
def get_model_metrics() -> dict[str, Any]:
    metrics_path = settings.trained_models_dir / "evaluation_metrics.json"
    if not metrics_path.exists():
        raise ModelNotReadyError()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    fix_path = settings.trained_models_dir / "final_fix_metrics.json"
    if fix_path.exists():
        data["final_fix"] = json.loads(fix_path.read_text(encoding="utf-8"))
    return data


@lru_cache(maxsize=1)
def _load_radioml_test_pool() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    base = settings.base_dir / "datasets" / "radioml2016a"
    npz_path = base / "radioml2016a.npz"
    splits_path = base / "splits.json"
    card_path = base / "DATASET_CARD.json"
    if not npz_path.exists() or not splits_path.exists() or not card_path.exists():
        raise HTTPException(status_code=404, detail="Local RadioML 2016.10A dataset not present.")
    npz = np.load(npz_path, allow_pickle=False)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    card = json.loads(card_path.read_text(encoding="utf-8"))
    test_idx = np.array(splits["test_idx"], dtype=np.int64)
    return (
        npz["X"][test_idx],
        npz["y"][test_idx],
        npz["snr"][test_idx],
        list(card["classes"]),
        list(card["snr_levels_db"]),
    )


class RadioMLDemoLoadRequest(BaseModel):
    modulation: str
    snr_db: int = 18
    seed: int | None = None


class RadioMLBatchRequest(BaseModel):
    snr_db: int = 18
    count: int = Field(default=50, ge=10, le=100)
    profile: Literal["radioml", "histgb", "hybrid_histgb"] = "histgb"
    seed: int = 42


@router.get("/ml/radioml-demo/info", summary="Check if local RadioML test windows are available")
def radioml_demo_info() -> dict[str, Any]:
    base = settings.base_dir / "datasets" / "radioml2016a"
    if not (base / "radioml2016a.npz").exists() or not (base / "splits.json").exists():
        return {"available": False, "classes": [], "snrs": []}
    card = json.loads((base / "DATASET_CARD.json").read_text(encoding="utf-8"))
    return {
        "available": True,
        "classes": card["classes"],
        "snrs": card["snr_levels_db"],
    }


@router.post(
    "/ml/radioml-demo/load",
    response_model=SignalMeta,
    summary="Load a real held-out RadioML 2016.10A test window into the Analyzer",
)
def load_radioml_test_window(
    req: RadioMLDemoLoadRequest,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMeta:
    x_te, y_te, s_te, classes, snrs = _load_radioml_test_pool()
    if req.modulation not in classes or req.snr_db not in snrs:
        raise HTTPException(status_code=400, detail="Invalid RadioML class or SNR level.")
    mask = (y_te == req.modulation) & (s_te == req.snr_db)
    indices = np.flatnonzero(mask)
    rng = np.random.default_rng(req.seed)
    chosen = int(rng.choice(indices))
    iq = x_te[chosen].astype(np.complex64)

    settings.ensure_data_dirs()
    sig_id = str(uuid.uuid4())
    tmp_path = settings.uploads_dir / f".tmp_{sig_id}.npy"
    np.save(tmp_path, iq, allow_pickle=False)
    h = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
    fsize = tmp_path.stat().st_size
    rel_path = f"uploads/{h}.npy"
    final_path = settings.data_dir / rel_path
    if not final_path.exists():
        tmp_path.replace(final_path)
    else:
        tmp_path.unlink(missing_ok=True)
    signal_store.upload_file_to_bucket(final_path, rel_path)

    rec = SignalRecord(
        id=sig_id,
        user_id=user_id,
        name=f"Real RadioML Test: {req.modulation} @ {req.snr_db} dB",
        source="sample",
        file_format="npy",
        file_path=rel_path,
        file_sha256=h,
        file_size_bytes=fsize,
        num_samples=len(iq),
        sample_rate_hz=200_000.0,
        center_freq_hz=None,
        duration_s=len(iq) / 200_000.0,
        true_label=req.modulation,
        generator_params_json=json.dumps(
            {"dataset": "RadioML 2016.10A (test split)", "snr_db": req.snr_db}
        ),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return signal_store._to_meta(rec)


@router.post(
    "/ml/radioml-demo/batch",
    summary="Classify 50 random held-out RadioML test windows at a chosen SNR",
)
def run_radioml_batch_demo(req: RadioMLBatchRequest) -> dict[str, Any]:
    x_te, y_te, s_te, _classes, snrs = _load_radioml_test_pool()
    if req.snr_db not in snrs:
        raise HTTPException(status_code=400, detail="Invalid RadioML SNR level.")
    indices = np.flatnonzero(s_te == req.snr_db)
    rng = np.random.default_rng(req.seed)
    chosen = rng.choice(indices, size=min(req.count, len(indices)), replace=False)

    items: list[dict[str, Any]] = []
    correct = 0
    fam_correct = 0
    accepted = 0
    accepted_correct = 0
    for idx in chosen:
        iq = x_te[int(idx)]
        true_lbl = str(y_te[int(idx)])
        res = predict_modulation(iq, fs=200_000.0, profile=req.profile)
        is_ok = res.predicted == true_lbl
        is_fam_ok = res.family_predicted == FAMILY_MAP.get(true_lbl, true_lbl)
        if is_ok:
            correct += 1
        if is_fam_ok:
            fam_correct += 1
        if not res.is_uncertain:
            accepted += 1
            if is_ok:
                accepted_correct += 1
        items.append(
            {
                "true_label": true_lbl,
                "predicted": res.predicted,
                "family_predicted": res.family_predicted,
                "confidence": res.confidence,
                "is_uncertain": res.is_uncertain,
                "correct": is_ok,
            }
        )

    n = len(items)
    return {
        "snr_db": req.snr_db,
        "count": n,
        "profile": req.profile,
        "accuracy": round(correct / max(n, 1), 4),
        "family_accuracy": round(fam_correct / max(n, 1), 4),
        "accepted_count": accepted,
        "coverage": round(accepted / max(n, 1), 4),
        "selective_accuracy": round(accepted_correct / max(accepted, 1), 4) if accepted else 0.0,
        "items": items,
    }
