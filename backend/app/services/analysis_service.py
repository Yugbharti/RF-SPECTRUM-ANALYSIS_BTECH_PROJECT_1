import json
import uuid
from datetime import datetime
from typing import Any, Literal

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.errors import AppError
from app.dsp.fft import compute_fft_spectrum, compute_welch_psd, downsample_spectrum
from app.dsp.metrics import compute_signal_metrics
from app.ml.anomaly import detect_anomalies
from app.ml.classifier import predict_modulation
from app.models.orm import AnalysisRecord, ModelRunRecord, SignalRecord
from app.models.schemas import (
    AnalysisReport,
    AnomalyResult,
    ClassificationResult,
    CompareResponse,
    CompareSignalEntry,
    DashboardStats,
    HistoryItem,
    HistoryResponse,
    MultiSignalAggregate,
    MultiSignalEntry,
    MultiSignalResponse,
    SignalMetrics,
    SpectrumResponse,
)
from app.services import signal_store
from app.services.report_service import generate_report_with_backend


def _ensure_model_run(db: Session, model_key: str) -> str | None:
    """Record or fetch ModelRunRecord for model provenance on every analysis."""
    meta_file = settings.trained_models_dir / f"{model_key}.meta.json"
    if not meta_file.exists():
        return None
    meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
    model_name = "isolation_forest" if model_key == "anomaly_iforest" else model_key
    version = str(meta.get("trained_at", "unknown"))

    existing = db.scalars(
        select(ModelRunRecord).where(
            ModelRunRecord.model_name == model_name,
            ModelRunRecord.version == version,
        )
    ).first()
    if existing is not None:
        return existing.id

    run = ModelRunRecord(
        id=str(uuid.uuid4()),
        model_name=model_name,
        version=version,
        trained_at=datetime.fromisoformat(version),
        sklearn_version=str(meta.get("sklearn_version", "unknown")),
        feature_names=list(meta.get("feature_names", [])),
        class_labels=meta.get("class_order"),
        metrics=meta.get("metrics", {}),
        artifact_path=str(settings.trained_models_dir / f"{model_key}.joblib"),
    )
    db.add(run)
    db.flush()
    return run.id


def _analysis_to_report(rec: AnalysisRecord) -> AnalysisReport:
    return AnalysisReport(
        id=rec.id,
        signal_id=rec.signal_id,
        created_at=rec.created_at,
        metrics=SignalMetrics(**rec.metrics),
        classification=ClassificationResult(**rec.classification),
        anomaly=AnomalyResult(**rec.anomaly),
        summary_text=rec.summary_text,
        findings=list(rec.findings),
    )


def _analysis_to_history_item(rec: AnalysisRecord, sig_name: str) -> HistoryItem:
    return HistoryItem(
        analysis_id=rec.id,
        signal_id=rec.signal_id,
        signal_name=sig_name,
        created_at=rec.created_at,
        predicted=rec.predicted_label,
        confidence=float(rec.confidence),
        snr_db=float(rec.snr_db) if rec.snr_db is not None else None,
        bandwidth_99_hz=float(rec.bandwidth_99_hz or 0.0),
        peak_freq_hz=float(rec.metrics.get("peak_freq_hz", 0.0)),
        is_anomaly=bool(rec.is_anomaly),
        anomaly_score=float(rec.anomaly_score),
    )


def run_full_analysis(
    db: Session,
    signal_id: str,
    model_name: Literal[
        "random_forest", "svm", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"
    ] = "random_forest",
    user_id: str | None = None,
) -> AnalysisReport:
    sig_rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(sig_rec)
    fs = float(sig_rec.sample_rate_hz)

    metrics = compute_signal_metrics(iq, fs=fs)
    classification = predict_modulation(iq, fs=fs, model_name=model_name)
    anomaly = detect_anomalies(iq, fs=fs)
    summary_text, findings, used_backend = generate_report_with_backend(
        metrics=metrics,
        classification=classification,
        anomaly=anomaly,
        fs=fs,
    )

    try:
        clf_run_id = _ensure_model_run(db, model_name)
        anom_run_id = _ensure_model_run(db, "anomaly_iforest")

        metrics_dict = metrics.model_dump(mode="json")
        clf_dict = classification.model_dump(mode="json")
        anom_dict = anomaly.model_dump(mode="json")

        row = AnalysisRecord(
            id=str(uuid.uuid4()),
            signal_id=sig_rec.id,
            user_id=user_id if user_id is not None else sig_rec.user_id,
            classifier_run_id=clf_run_id,
            anomaly_run_id=anom_run_id,
            metrics=metrics_dict,
            classification=clf_dict,
            anomaly=anom_dict,
            summary_text=summary_text,
            findings=findings,
            predicted_label=classification.predicted,
            confidence=float(classification.confidence),
            snr_db=metrics.snr_db,
            bandwidth_99_hz=float(metrics.bandwidth_99_hz),
            is_anomaly=bool(anomaly.is_anomaly),
            anomaly_score=float(anomaly.score),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        report = _analysis_to_report(row)
        report.report_backend = used_backend
        return report
    except Exception:
        db.rollback()
        raise


def get_latest_report(
    db: Session,
    signal_id: str,
    user_id: str | None = None,
) -> tuple[AnalysisReport, SignalRecord]:
    sig_rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    row = db.scalars(
        select(AnalysisRecord)
        .where(
            AnalysisRecord.signal_id == signal_id,
            AnalysisRecord.deleted_at.is_(None),
        )
        .order_by(AnalysisRecord.created_at.desc())
        .limit(1)
    ).first()
    if row is None:
        raise AppError(
            f"No analysis found for signal '{signal_id}'. Run analyze first.",
            code="analysis_not_found",
            status_code=404,
        )
    return _analysis_to_report(row), sig_rec


def list_history(
    db: Session,
    label: str | None = None,
    anomaly: bool | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    limit: int = 50,
    offset: int = 0,
    include_deleted: bool = False,
    user_id: str | None = None,
) -> HistoryResponse:
    stmt = (
        select(AnalysisRecord, SignalRecord.name)
        .join(SignalRecord, AnalysisRecord.signal_id == SignalRecord.id)
        .order_by(AnalysisRecord.created_at.desc())
    )
    if user_id is not None:
        stmt = stmt.where(SignalRecord.user_id == user_id)
    if not include_deleted:
        stmt = stmt.where(
            AnalysisRecord.deleted_at.is_(None),
            SignalRecord.deleted_at.is_(None),
        )
    if label is not None:
        stmt = stmt.where(AnalysisRecord.predicted_label == label)
    if anomaly is not None:
        stmt = stmt.where(AnalysisRecord.is_anomaly == anomaly)
    if start_date is not None:
        stmt = stmt.where(AnalysisRecord.created_at >= start_date)
    if end_date is not None:
        stmt = stmt.where(AnalysisRecord.created_at <= end_date)

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = int(db.scalar(count_stmt) or 0)

    rows = db.execute(stmt.limit(limit).offset(offset)).all()
    items = [_analysis_to_history_item(rec, sig_name) for rec, sig_name in rows]
    return HistoryResponse(items=items, total=total, limit=limit, offset=offset)


def list_all_reports(
    db: Session,
    include_deleted: bool = False,
    user_id: str | None = None,
) -> list[AnalysisReport]:
    stmt = select(AnalysisRecord).order_by(AnalysisRecord.created_at.desc())
    if user_id is not None:
        stmt = stmt.where(AnalysisRecord.user_id == user_id)
    if not include_deleted:
        stmt = stmt.where(AnalysisRecord.deleted_at.is_(None))
    rows = db.scalars(stmt).all()
    return [_analysis_to_report(r) for r in rows]


def compare_signals(
    db: Session,
    signal_ids: list[str],
    user_id: str | None = None,
) -> CompareResponse:
    entries: list[CompareSignalEntry] = []
    for sid in signal_ids:
        rec = signal_store.get_signal_record(db, sid, user_id=user_id)
        iq = signal_store.load_signal_iq(rec)
        fs = float(rec.sample_rate_hz)
        metrics = compute_signal_metrics(iq, fs=fs)

        freqs_fft, mag_db = compute_fft_spectrum(iq, fs=fs)
        freqs_psd, _, psd_db = compute_welch_psd(iq, fs=fs)
        mag_on_psd = np.interp(freqs_psd, freqs_fft, mag_db)
        absolute = rec.center_freq_hz is not None
        shift = float(rec.center_freq_hz) if rec.center_freq_hz is not None else 0.0
        f_list, m_list, p_list = downsample_spectrum(freqs_psd + shift, mag_on_psd, psd_db, 1024)

        entries.append(
            CompareSignalEntry(
                signal=signal_store.record_to_meta(rec),
                metrics=metrics,
                spectrum=SpectrumResponse(
                    freq_hz=f_list,
                    magnitude_db=m_list,
                    psd_db=p_list,
                    absolute=absolute,
                ),
            )
        )
    return CompareResponse(signals=entries)


def get_dashboard_stats(db: Session, user_id: str | None = None) -> DashboardStats:
    sig_filters = [SignalRecord.deleted_at.is_(None)]
    if user_id is not None:
        sig_filters.append(SignalRecord.user_id == user_id)
    total_signals = int(
        db.scalar(select(func.count()).select_from(SignalRecord).where(*sig_filters)) or 0
    )
    analysis_stmt = (
        select(AnalysisRecord, SignalRecord.name)
        .join(SignalRecord, AnalysisRecord.signal_id == SignalRecord.id)
        .where(AnalysisRecord.deleted_at.is_(None), SignalRecord.deleted_at.is_(None))
        .order_by(AnalysisRecord.created_at.desc())
    )
    if user_id is not None:
        analysis_stmt = analysis_stmt.where(SignalRecord.user_id == user_id)
    rows = db.execute(analysis_stmt).all()

    total_analyses = len(rows)
    anomaly_count = 0
    class_distribution: dict[str, int] = {}
    recent_activity: list[HistoryItem] = []

    for idx, (rec, sig_name) in enumerate(rows):
        item = _analysis_to_history_item(rec, sig_name)
        if item.is_anomaly:
            anomaly_count += 1
        class_distribution[item.predicted] = class_distribution.get(item.predicted, 0) + 1
        if idx < 10:
            recent_activity.append(item)

    return DashboardStats(
        total_signals=total_signals,
        total_analyses=total_analyses,
        anomaly_count=anomaly_count,
        class_distribution=class_distribution,
        recent_activity=recent_activity,
    )


def run_multi_signal_analysis(
    db: Session,
    signal_ids: list[str],
    model_name: Literal[
        "random_forest", "svm", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"
    ] = "hybrid_histgb",
    user_id: str | None = None,
) -> MultiSignalResponse:
    entries: list[MultiSignalEntry] = []
    class_counts: dict[str, int] = {}
    snrs: list[float] = []
    anomaly_count = 0

    for sid in signal_ids:
        rec = signal_store.get_signal_record(db, sid, user_id=user_id)
        iq = signal_store.load_signal_iq(rec)
        fs = float(rec.sample_rate_hz)

        metrics = compute_signal_metrics(iq, fs=fs)
        classification = predict_modulation(iq, fs=fs, model_name=model_name)
        anomaly = detect_anomalies(iq, fs=fs)

        freqs_fft, mag_db = compute_fft_spectrum(iq, fs=fs)
        freqs_psd, _, psd_db = compute_welch_psd(iq, fs=fs)
        mag_on_psd = np.interp(freqs_psd, freqs_fft, mag_db)
        absolute = rec.center_freq_hz is not None
        shift = float(rec.center_freq_hz) if rec.center_freq_hz is not None else 0.0
        f_list, m_list, p_list = downsample_spectrum(freqs_psd + shift, mag_on_psd, psd_db, 1024)

        class_counts[classification.predicted] = class_counts.get(classification.predicted, 0) + 1
        if metrics.snr_db is not None:
            snrs.append(float(metrics.snr_db))
        if anomaly.is_anomaly:
            anomaly_count += 1

        entries.append(
            MultiSignalEntry(
                signal=signal_store.record_to_meta(rec),
                metrics=metrics,
                classification=classification,
                anomaly=anomaly,
                spectrum=SpectrumResponse(
                    freq_hz=f_list,
                    magnitude_db=m_list,
                    psd_db=p_list,
                    absolute=absolute,
                ),
            )
        )

    dominant = max(class_counts.items(), key=lambda kv: kv[1])[0] if class_counts else "Unknown"
    mean_snr = round(float(np.mean(snrs)), 2) if snrs else None
    return MultiSignalResponse(
        entries=entries,
        aggregate=MultiSignalAggregate(
            total_signals=len(entries),
            anomaly_count=anomaly_count,
            mean_snr_db=mean_snr,
            dominant_modulation=dominant,
            class_counts=class_counts,
        ),
    )
