import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.deps import get_current_user_id
from app.core.errors import ModelNotReadyError
from app.database.session import get_db
from app.ml.anomaly import detect_anomalies
from app.ml.classifier import predict_modulation
from app.models.schemas import AnomalyResult, ClassificationResult
from app.services import signal_store

router = APIRouter(tags=["ml"])


@router.post(
    "/signals/{signal_id}/classify",
    response_model=ClassificationResult,
    summary="Classify modulation of a stored signal",
)
def classify_signal(
    signal_id: str,
    model: Literal["random_forest", "svm"] = Query(default="random_forest"),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> ClassificationResult:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    return predict_modulation(iq=iq, fs=rec.sample_rate_hz, model_name=model)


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
    return json.loads(metrics_path.read_text(encoding="utf-8"))
