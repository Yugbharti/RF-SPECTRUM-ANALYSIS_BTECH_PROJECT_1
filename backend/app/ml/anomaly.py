import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.core.constants import ANOMALY_DISCLAIMER, MODULATION_CLASSES
from app.core.errors import ModelNotReadyError
from app.dsp.generators import generate
from app.ml.features import FEATURE_NAMES, extract_features
from app.models.schemas import AnomalyContributingFeature, AnomalyResult

_EPS = 1e-9


def train_anomaly_detector(
    train_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Train IsolationForest on in-distribution training split (all 7 classes,
    SNR >= -5 dB or Noise).
    """
    mask = train_df["snr_db"].isna() | (train_df["snr_db"] >= -5.0)
    in_dist = train_df[mask]
    x_train = in_dist[FEATURE_NAMES].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)

    iforest = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=seed,
        n_jobs=-1,
    )
    iforest.fit(x_scaled)

    pipe = Pipeline([("scaler", scaler), ("iforest", iforest)])

    raw_scores = -iforest.decision_function(x_scaled)
    raw_min = float(np.min(raw_scores))
    raw_max = float(np.max(raw_scores))
    span = max(raw_max - raw_min, _EPS)
    # decision_function == 0 corresponds to raw_score == 0
    threshold = float(np.clip((0.0 - raw_min) / span, 0.0, 1.0))

    meta: dict[str, Any] = {
        "model_name": "anomaly_iforest",
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "train_samples": len(x_train),
        "contamination": 0.03,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "threshold": round(threshold, 4),
        "feature_means": [float(v) for v in scaler.mean_],
        "feature_stds": [float(v) for v in scaler.scale_],
    }
    return pipe, meta


def save_anomaly_model(
    pipe: Pipeline,
    meta: dict[str, Any],
    models_dir: Path | None = None,
) -> None:
    base = models_dir or settings.trained_models_dir
    base.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, base / "anomaly_iforest.joblib", compress=3)
    (base / "anomaly_iforest.meta.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )


@lru_cache(maxsize=1)
def load_anomaly_model(models_dir_str: str | None = None) -> tuple[Pipeline, dict[str, Any]]:
    base = Path(models_dir_str) if models_dir_str else settings.trained_models_dir
    model_path = base / "anomaly_iforest.joblib"
    meta_path = base / "anomaly_iforest.meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotReadyError()

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_names") != FEATURE_NAMES:
        raise RuntimeError("Anomaly feature list mismatch. Retrain with `make train`.")

    pipe: Pipeline = joblib.load(model_path)
    return pipe, meta


def detect_anomalies(
    iq: np.ndarray,
    fs: float,
    models_dir: Path | None = None,
) -> AnomalyResult:
    dir_str = str(models_dir) if models_dir else None
    pipe, meta = load_anomaly_model(dir_str)

    feats = extract_features(iq, fs=fs)
    x_scaled = pipe.named_steps["scaler"].transform(feats.reshape(1, -1))
    raw_score = float(-pipe.named_steps["iforest"].decision_function(x_scaled)[0])

    raw_min = float(meta["raw_min"])
    raw_max = float(meta["raw_max"])
    span = max(raw_max - raw_min, _EPS)
    norm_score = float(np.clip((raw_score - raw_min) / span, 0.0, 1.0))
    threshold = float(meta["threshold"])
    is_anomaly = norm_score >= threshold

    means = np.asarray(meta["feature_means"], dtype=np.float64)
    stds = np.asarray(meta["feature_stds"], dtype=np.float64)
    z_scores = (feats - means) / (stds + _EPS)

    ranked_idx = np.argsort(np.abs(z_scores))[::-1][:5]
    contributing = [
        AnomalyContributingFeature(
            name=FEATURE_NAMES[int(idx)],
            value=round(float(feats[int(idx)]), 4),
            z_score=round(float(z_scores[int(idx)]), 3),
        )
        for idx in ranked_idx
    ]

    return AnomalyResult(
        is_anomaly=is_anomaly,
        score=round(norm_score, 4),
        threshold=round(threshold, 4),
        contributing_features=contributing,
        disclaimer=ANOMALY_DISCLAIMER,
    )


def evaluate_anomaly_detector(
    pipe: Pipeline,
    meta: dict[str, Any],
    test_df: pd.DataFrame,
    samples_per_anomaly: int = 90,
    seed: int = 7777,
) -> dict[str, Any]:
    """
    Evaluate false-positive rate on normal held-out test signals (SNR >= -5 dB or Noise)
    and detection rate on injected anomalies (cw_spur, burst, wideband_jammer).
    """
    raw_min = float(meta["raw_min"])
    raw_max = float(meta["raw_max"])
    span = max(raw_max - raw_min, _EPS)
    threshold = float(meta["threshold"])

    def _is_flagged(x_mat: np.ndarray) -> np.ndarray:
        x_sc = pipe.named_steps["scaler"].transform(x_mat)
        raw = -pipe.named_steps["iforest"].decision_function(x_sc)
        scores = np.clip((raw - raw_min) / span, 0.0, 1.0)
        return scores >= threshold

    normal_mask = test_df["snr_db"].isna() | (test_df["snr_db"] >= -5.0)
    normal_df = test_df[normal_mask]
    x_norm = normal_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    fpr = float(np.mean(_is_flagged(x_norm)))

    rng = np.random.default_rng(seed)
    sig_classes = [c for c in MODULATION_CLASSES if c != "Noise"]
    snrs = [0.0, 10.0, 20.0]

    detection_rates: dict[str, float] = {}
    for extra in ("cw_spur", "burst", "wideband_jammer"):
        x_anom: list[np.ndarray] = []
        for idx in range(samples_per_anomaly):
            cls = sig_classes[idx % len(sig_classes)]
            snr = snrs[idx % len(snrs)]
            rec_seed = int(rng.integers(0, 2**31 - 1))
            iq, _ = generate(
                modulation=cls,
                snr_db=snr,
                num_samples=4096,
                sample_rate_hz=1_000_000.0,
                seed=rec_seed,
                extra=extra,
            )
            x_anom.append(extract_features(iq, fs=1_000_000.0))
        flags = _is_flagged(np.vstack(x_anom))
        detection_rates[extra] = round(float(np.mean(flags)), 4)

    return {
        "normal_test_count": len(normal_df),
        "false_positive_rate": round(fpr, 4),
        "samples_per_anomaly_type": samples_per_anomaly,
        "detection_rates": detection_rates,
    }
