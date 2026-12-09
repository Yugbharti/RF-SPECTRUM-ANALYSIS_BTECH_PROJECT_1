from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_id
from app.database.session import get_db
from app.models.schemas import SampleInfo, SignalMeta
from app.services import signal_store

router = APIRouter(prefix="/samples", tags=["samples"])


@router.get("", response_model=list[SampleInfo], summary="List built-in sample signals")
def list_samples() -> list[SampleInfo]:
    return signal_store.list_builtin_samples()


@router.post("/{name}/load", response_model=SignalMeta, summary="Register a built-in sample")
def load_sample(
    name: str,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMeta:
    return signal_store.load_builtin_sample(db=db, sample_name=name, user_id=user_id)
