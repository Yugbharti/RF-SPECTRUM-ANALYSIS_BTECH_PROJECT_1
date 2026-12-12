import hashlib
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import UploadFile
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import ALLOWED_EXTENSIONS
from app.core.errors import InvalidSignalError, SignalNotFoundError
from app.dsp.generators import generate
from app.dsp.loaders import load_iq_file, sanitize_filename
from app.models.orm import AnalysisRecord, SignalRecord
from app.models.schemas import GenerateRequest, SampleInfo, SignalListResponse, SignalMeta
from app.services.object_storage import (
    delete_object_from_bucket,
    download_file_from_bucket,
    upload_file_to_bucket,
)


def record_to_meta(rec: SignalRecord) -> SignalMeta:
    return SignalMeta(
        id=rec.id,
        name=rec.name,
        source=rec.source,  # type: ignore[arg-type]
        file_format=rec.file_format,
        num_samples=int(rec.num_samples),
        sample_rate_hz=float(rec.sample_rate_hz),
        center_freq_hz=float(rec.center_freq_hz) if rec.center_freq_hz is not None else None,
        duration_s=float(rec.num_samples) / float(rec.sample_rate_hz),
        created_at=rec.created_at,
        true_label=rec.true_label,
        file_sha256=rec.file_sha256,
        deleted_at=rec.deleted_at,
    )


def resolve_signal_file_path(rec: SignalRecord) -> Path:
    """Resolve stored relative file_path to an absolute path in DATA_DIR or samples_dir."""
    rel = Path(rec.file_path)
    if rel.is_absolute():
        return rel
    if rec.source == "sample":
        return settings.samples_dir / rel.name
    return settings.data_dir / rel


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def save_uploaded_signal(
    db: Session,
    file: UploadFile,
    sample_rate_hz: float | None,
    center_freq_hz: float | None = None,
    name: str | None = None,
    user_id: str | None = None,
) -> SignalMeta:
    settings.ensure_data_dirs()

    safe_orig = sanitize_filename(file.filename)
    ext = Path(safe_orig).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidSignalError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            code="unsupported_extension",
        )

    tmp_path = settings.uploads_dir / f".tmp_{uuid.uuid4()}{ext}"
    total_bytes = 0
    chunk_size = 1024 * 1024
    hasher = hashlib.sha256()

    try:
        with tmp_path.open("wb") as out_f:
            while True:
                chunk = file.file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise InvalidSignalError(
                        f"File exceeds maximum allowed size of {settings.max_upload_bytes} bytes.",
                        code="file_too_large",
                    )
                hasher.update(chunk)
                out_f.write(chunk)

        if total_bytes == 0:
            raise InvalidSignalError("Uploaded file is empty.", code="empty_file")

        file_sha256 = hasher.hexdigest()
        _, meta = load_iq_file(tmp_path)

        effective_fs = sample_rate_hz if sample_rate_hz is not None else meta.get("sample_rate_hz")
        if effective_fs is None or float(effective_fs) <= 0:
            raise InvalidSignalError(
                "A positive sample_rate_hz (> 0) is required.",
                code="invalid_sample_rate",
            )

        effective_cf = center_freq_hz if center_freq_hz is not None else meta.get("center_freq_hz")
        eff_cf_float = float(effective_cf) if effective_cf is not None else None
        display_name = name.strip() if name and name.strip() else Path(safe_orig).stem

        # Check SHA-256 deduplication for active signals
        existing_stmt = select(SignalRecord).where(
            SignalRecord.file_sha256 == file_sha256,
            SignalRecord.deleted_at.is_(None),
            SignalRecord.sample_rate_hz == float(effective_fs),
            SignalRecord.name == display_name,
        )
        if user_id is not None:
            existing_stmt = existing_stmt.where(SignalRecord.user_id == user_id)
        if eff_cf_float is None:
            existing_stmt = existing_stmt.where(SignalRecord.center_freq_hz.is_(None))
        else:
            existing_stmt = existing_stmt.where(SignalRecord.center_freq_hz == eff_cf_float)

        existing = db.scalars(existing_stmt.limit(1)).first()
        if existing is not None:
            tmp_path.unlink(missing_ok=True)
            return record_to_meta(existing)

        rel_path = f"uploads/{file_sha256}{ext}"
        final_path = settings.data_dir / rel_path

        rec = SignalRecord(
            id=str(uuid.uuid4()),
            user_id=user_id,
            name=display_name,
            source="upload",
            file_format=meta["file_format"],
            file_path=rel_path,
            file_sha256=file_sha256,
            file_size_bytes=total_bytes,
            num_samples=int(meta["total_file_samples"]),
            sample_rate_hz=float(effective_fs),
            center_freq_hz=eff_cf_float,
            true_label=None,
            generator_params=None,
        )
        db.add(rec)
        db.flush()

        if final_path.exists():
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, final_path)
            upload_file_to_bucket(final_path, rel_path)

        db.commit()
        db.refresh(rec)
        return record_to_meta(rec)
    except Exception:
        db.rollback()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def create_generated_signal(
    db: Session,
    req: GenerateRequest,
    user_id: str | None = None,
) -> SignalMeta:
    settings.ensure_data_dirs()
    if req.profile == "radioml_like":
        from app.dsp.generators import _inject_anomaly
        from app.dsp.generators_radioml import generate_radioml_like, get_radioml_classes

        valid = get_radioml_classes()
        if req.modulation not in valid:
            raise InvalidSignalError(
                f"Unsupported modulation '{req.modulation}' for radioml_like. Valid: {valid}"
            )
        iq, params = generate_radioml_like(
            modulation=req.modulation,
            snr_db=req.snr_db,
            seed=req.seed,
            num_samples=req.num_samples,
            sample_rate_hz=req.sample_rate_hz,
        )
        if req.extra != "none":
            rng_inj = np.random.default_rng(req.seed)
            iq, inj_meta = _inject_anomaly(
                iq, req.extra, float(req.sample_rate_hz), rng_inj
            )
            params["extra"] = req.extra
            params["anomaly_injection"] = inj_meta
    else:
        from app.core.constants import MODULATION_CLASSES

        if req.modulation not in MODULATION_CLASSES:
            raise InvalidSignalError(
                f"Unsupported modulation '{req.modulation}' for textbook profile. "
                f"Valid: {MODULATION_CLASSES}"
            )
        iq, params = generate(
            modulation=req.modulation,
            snr_db=req.snr_db,
            num_samples=req.num_samples,
            sample_rate_hz=req.sample_rate_hz,
            seed=req.seed,
            extra=req.extra,
        )
        params["profile"] = "textbook"

    tmp_path = settings.uploads_dir / f".tmp_{uuid.uuid4()}.npy"
    try:
        np.save(tmp_path, iq, allow_pickle=False)
        file_sha256, file_size = _sha256_file(tmp_path)
        rel_path = f"uploads/{file_sha256}.npy"
        final_path = settings.data_dir / rel_path

        suffix = f" ({req.extra})" if req.extra != "none" else ""
        display_name = f"Synthetic {req.modulation} @ {req.snr_db:g} dB{suffix}"

        rec = SignalRecord(
            id=str(uuid.uuid4()),
            user_id=user_id,
            name=display_name,
            source="generated",
            file_format="npy",
            file_path=rel_path,
            file_sha256=file_sha256,
            file_size_bytes=file_size,
            num_samples=len(iq),
            sample_rate_hz=float(req.sample_rate_hz),
            center_freq_hz=None,
            true_label=req.modulation,
            generator_params=params,
        )
        db.add(rec)
        db.flush()

        if final_path.exists():
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, final_path)
            upload_file_to_bucket(final_path, rel_path)

        db.commit()
        db.refresh(rec)
        return record_to_meta(rec)
    except Exception:
        db.rollback()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def list_builtin_samples() -> list[SampleInfo]:
    import json

    manifest_path = settings.samples_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    raw: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [SampleInfo(**item) for item in raw]


def load_builtin_sample(
    db: Session,
    sample_name: str,
    user_id: str | None = None,
) -> SignalMeta:
    samples = list_builtin_samples()
    match = next((s for s in samples if s.name == sample_name), None)
    if match is None:
        raise SignalNotFoundError(sample_name)

    sample_path = settings.samples_dir / match.filename
    iq, _ = load_iq_file(sample_path)
    file_sha256, file_size = _sha256_file(sample_path)

    rec = SignalRecord(
        id=str(uuid.uuid4()),
        user_id=user_id,
        name=match.name,
        source="sample",
        file_format=match.file_format,
        file_path=f"samples/{match.filename}",
        file_sha256=file_sha256,
        file_size_bytes=file_size,
        num_samples=len(iq),
        sample_rate_hz=float(match.sample_rate_hz),
        center_freq_hz=match.center_freq_hz,
        true_label=match.true_label,
        generator_params={"sample_name": match.name},
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return record_to_meta(rec)


def list_signals(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    include_deleted: bool = False,
    user_id: str | None = None,
) -> SignalListResponse:
    base_filter = [] if include_deleted else [SignalRecord.deleted_at.is_(None)]
    if user_id is not None:
        base_filter.append(SignalRecord.user_id == user_id)
    total = int(db.scalar(select(func.count()).select_from(SignalRecord).where(*base_filter)) or 0)
    rows = db.scalars(
        select(SignalRecord)
        .where(*base_filter)
        .order_by(SignalRecord.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return SignalListResponse(
        items=[record_to_meta(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


def get_signal_record(
    db: Session,
    signal_id: str,
    include_deleted: bool = False,
    user_id: str | None = None,
) -> SignalRecord:
    stmt = select(SignalRecord).where(SignalRecord.id == signal_id)
    if not include_deleted:
        stmt = stmt.where(SignalRecord.deleted_at.is_(None))
    if user_id is not None:
        stmt = stmt.where(SignalRecord.user_id == user_id)
    rec = db.scalars(stmt).first()
    if rec is None:
        raise SignalNotFoundError(signal_id)
    return rec


def soft_delete_signal(db: Session, signal_id: str, user_id: str | None = None) -> None:
    """Soft-delete a signal and its analyses by setting deleted_at."""
    rec = get_signal_record(db, signal_id, include_deleted=False, user_id=user_id)
    now = datetime.now(UTC)
    rec.deleted_at = now
    db.execute(
        update(AnalysisRecord)
        .where(AnalysisRecord.signal_id == signal_id, AnalysisRecord.deleted_at.is_(None))
        .values(deleted_at=now)
    )
    db.commit()


def purge_signal(db: Session, signal_id: str, user_id: str | None = None) -> None:
    """Permanently delete a signal, its analyses (first), and its unreferenced file."""
    rec = get_signal_record(db, signal_id, include_deleted=True, user_id=user_id)
    sha256 = rec.file_sha256
    source = rec.source
    rel_path = rec.file_path
    abs_path = resolve_signal_file_path(rec)

    try:
        db.execute(delete(AnalysisRecord).where(AnalysisRecord.signal_id == signal_id))
        db.delete(rec)
        db.flush()

        remaining = int(
            db.scalar(
                select(func.count())
                .select_from(SignalRecord)
                .where(SignalRecord.file_sha256 == sha256)
            )
            or 0
        )
        db.commit()
    except Exception:
        db.rollback()
        raise

    if remaining == 0 and source in {"upload", "generated"}:
        if abs_path.exists():
            abs_path.unlink(missing_ok=True)
        delete_object_from_bucket(rel_path)


def load_signal_iq(rec: SignalRecord, max_samples: int | None = None) -> np.ndarray:
    cap = max_samples if max_samples is not None else settings.max_analysis_samples
    abs_path = resolve_signal_file_path(rec)
    if not abs_path.exists() and rec.source in {"upload", "generated"}:
        download_file_from_bucket(rec.file_path, abs_path)
    iq, _ = load_iq_file(abs_path, max_samples=cap)
    return iq
