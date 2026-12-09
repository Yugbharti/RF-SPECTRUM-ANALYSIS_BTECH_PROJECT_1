from fastapi import APIRouter

from app.core.config import settings
from app.database.session import verify_database_connection
from app.models.schemas import HealthResponse
from app.services.object_storage import check_bucket_health

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health, database, object storage, and model status",
)
def get_health() -> HealthResponse:
    rf_path = settings.trained_models_dir / "random_forest.joblib"
    svm_path = settings.trained_models_dir / "svm.joblib"
    anomaly_path = settings.trained_models_dir / "anomaly_iforest.joblib"

    db_status = "ok"
    rev: str | None = None
    try:
        rev = verify_database_connection()
    except Exception:
        db_status = "error"

    storage_status = check_bucket_health()

    return HealthResponse(
        status="ok",
        version=settings.app_version,
        database=db_status,  # type: ignore[arg-type]
        alembic_revision=rev,
        object_storage=storage_status,  # type: ignore[arg-type]
        models_loaded={
            "random_forest": rf_path.exists(),
            "svm": svm_path.exists(),
            "anomaly": anomaly_path.exists(),
        },
    )
