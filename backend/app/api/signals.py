from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_id
from app.database.session import get_db
from app.models.schemas import GenerateRequest, SignalListResponse, SignalMeta
from app.services import signal_store

router = APIRouter(prefix="/signals", tags=["signals"])


@router.post("/upload", response_model=SignalMeta, summary="Upload an IQ signal file")
def upload_signal(
    file: UploadFile = File(...),
    sample_rate_hz: float | None = Form(default=None),
    center_freq_hz: float | None = Form(default=None),
    name: str | None = Form(default=None),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMeta:
    return signal_store.save_uploaded_signal(
        db=db,
        file=file,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        name=name,
        user_id=user_id,
    )


@router.post("/generate", response_model=SignalMeta, summary="Generate a synthetic IQ signal")
def generate_signal(
    req: GenerateRequest,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMeta:
    return signal_store.create_generated_signal(db=db, req=req, user_id=user_id)


@router.get("", response_model=SignalListResponse, summary="List stored signals")
def list_signals(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    include_deleted: bool = Query(default=False),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalListResponse:
    return signal_store.list_signals(
        db=db,
        limit=limit,
        offset=offset,
        include_deleted=include_deleted,
        user_id=user_id,
    )


@router.get("/{signal_id}", response_model=SignalMeta, summary="Get signal metadata")
def get_signal(
    signal_id: str,
    include_deleted: bool = Query(default=False),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMeta:
    rec = signal_store.get_signal_record(
        db=db,
        signal_id=signal_id,
        include_deleted=include_deleted,
        user_id=user_id,
    )
    return signal_store.record_to_meta(rec)


@router.delete("/{signal_id}", summary="Soft-delete signal and its analyses")
def delete_signal(
    signal_id: str,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> dict[str, str | bool]:
    signal_store.soft_delete_signal(db=db, signal_id=signal_id, user_id=user_id)
    return {"deleted": True, "soft_deleted": True, "id": signal_id}


@router.post("/{signal_id}/purge", summary="Permanently purge signal, analyses, and file")
def purge_signal(
    signal_id: str,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> dict[str, str | bool]:
    signal_store.purge_signal(db=db, signal_id=signal_id, user_id=user_id)
    return {"purged": True, "id": signal_id}
