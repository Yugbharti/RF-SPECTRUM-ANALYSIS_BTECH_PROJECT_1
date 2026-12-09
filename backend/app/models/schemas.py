from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    database: Literal["ok", "error"]
    alembic_revision: str | None = None
    object_storage: Literal["ok", "error", "disabled"] = "disabled"
    models_loaded: dict[str, bool]


class SignalMeta(BaseModel):
    id: str
    name: str
    source: Literal["upload", "sample", "generated"]
    file_format: str | None = None
    num_samples: int
    sample_rate_hz: float
    center_freq_hz: float | None = None
    duration_s: float
    created_at: datetime
    true_label: str | None = None
    file_sha256: str | None = None
    deleted_at: datetime | None = None


class SignalListResponse(BaseModel):
    items: list[SignalMeta]
    total: int
    limit: int
    offset: int


class SampleInfo(BaseModel):
    name: str
    filename: str
    file_format: str
    sample_rate_hz: float
    center_freq_hz: float | None = None
    num_samples: int
    true_label: str
    description: str


class GenerateRequest(BaseModel):
    modulation: Literal["AM", "FM", "BPSK", "QPSK", "8PSK", "16QAM", "Noise"]
    snr_db: float = Field(ge=-20, le=40)
    num_samples: int = Field(default=8192, ge=1024, le=2**20)
    sample_rate_hz: float = Field(default=1_000_000, gt=0)
    seed: int | None = None
    extra: Literal["none", "cw_spur", "burst", "wideband_jammer"] = "none"


class SignalMetrics(BaseModel):
    snr_db: float | None
    snr_confidence: Literal["high", "medium", "low"]
    peak_freq_hz: float
    bandwidth_99_hz: float
    bandwidth_3db_hz: float
    signal_power_db: float
    mean_i: float
    mean_q: float
    var_i: float
    var_q: float
    spectral_entropy: float
    papr_db: float


class SpectrumResponse(BaseModel):
    freq_hz: list[float]
    magnitude_db: list[float]
    psd_db: list[float]
    absolute: bool


class SpectrogramResponse(BaseModel):
    time_s: list[float]
    freq_hz: list[float]
    power_db: list[list[float]]


class WaveformResponse(BaseModel):
    time_s: list[float]
    i: list[float]
    q: list[float]
    magnitude: list[float]


class ConstellationResponse(BaseModel):
    i: list[float]
    q: list[float]


class ClassProbability(BaseModel):
    label: str
    probability: float


class ClassificationResult(BaseModel):
    model: Literal["random_forest", "svm"]
    predicted: str
    confidence: float
    probabilities: list[ClassProbability]
    top_features: list[tuple[str, float]]
    warnings: list[str]


class AnomalyContributingFeature(BaseModel):
    name: str
    value: float
    z_score: float


class AnomalyResult(BaseModel):
    is_anomaly: bool
    score: float
    threshold: float
    contributing_features: list[AnomalyContributingFeature]
    disclaimer: str


class AnalysisReport(BaseModel):
    id: str
    signal_id: str
    created_at: datetime
    metrics: SignalMetrics
    classification: ClassificationResult
    anomaly: AnomalyResult
    summary_text: str
    findings: list[str]


class HistoryItem(BaseModel):
    analysis_id: str
    signal_id: str
    signal_name: str
    created_at: datetime
    predicted: str
    confidence: float
    snr_db: float | None
    bandwidth_99_hz: float
    peak_freq_hz: float
    is_anomaly: bool
    anomaly_score: float


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


class CompareRequest(BaseModel):
    signal_ids: list[str] = Field(min_length=2, max_length=2)


class CompareSignalEntry(BaseModel):
    signal: SignalMeta
    metrics: SignalMetrics
    spectrum: SpectrumResponse


class CompareResponse(BaseModel):
    signals: list[CompareSignalEntry]


class DashboardStats(BaseModel):
    total_signals: int
    total_analyses: int
    anomaly_count: int
    class_distribution: dict[str, int]
    recent_activity: list[HistoryItem]
