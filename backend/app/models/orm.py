from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class SignalRecord(Base):
    __tablename__ = "signals"
    __table_args__ = (
        CheckConstraint("source IN ('upload','sample','generated')", name="ck_signals_source"),
        CheckConstraint("num_samples >= 1024", name="ck_signals_num_samples"),
        CheckConstraint("sample_rate_hz > 0", name="ck_signals_sample_rate"),
        Index("ix_signals_created_at", text("created_at DESC")),
        Index("ix_signals_sha256", "file_sha256"),
        Index(
            "ix_signals_active",
            text("created_at DESC"),
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    file_format: Mapped[str | None] = mapped_column(Text, nullable=True)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    num_samples: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sample_rate_hz: Mapped[float] = mapped_column(Float, nullable=False)
    center_freq_hz: Mapped[float | None] = mapped_column(Float, nullable=True)
    true_label: Mapped[str | None] = mapped_column(Text, nullable=True)
    generator_params: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=text("now()"),
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    analyses: Mapped[list["AnalysisRecord"]] = relationship(back_populates="signal")


class ModelRunRecord(Base):
    __tablename__ = "model_runs"
    __table_args__ = (UniqueConstraint("model_name", "version", name="uq_model_runs_name_ver"),)

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sklearn_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature_names: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    class_labels: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=text("now()"),
    )


class AnalysisRecord(Base):
    __tablename__ = "analyses"
    __table_args__ = (
        Index("ix_analyses_signal", "signal_id", text("created_at DESC")),
        Index("ix_analyses_created_at", text("created_at DESC")),
        Index("ix_analyses_label", "predicted_label"),
        Index(
            "ix_analyses_anomaly",
            "is_anomaly",
            postgresql_where=text("is_anomaly"),
        ),
    )

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    signal_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("signals.id", ondelete="RESTRICT"),
        nullable=False,
    )
    user_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    classifier_run_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("model_runs.id"),
        nullable=True,
    )
    anomaly_run_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("model_runs.id"),
        nullable=True,
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    classification: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    anomaly: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    findings: Mapped[list[str]] = mapped_column(JSONB, nullable=False)

    # Denormalized columns for fast filtering/sorting (always written in same tx)
    predicted_label: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    snr_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    bandwidth_99_hz: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=text("now()"),
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    signal: Mapped[SignalRecord] = relationship(back_populates="analyses")
