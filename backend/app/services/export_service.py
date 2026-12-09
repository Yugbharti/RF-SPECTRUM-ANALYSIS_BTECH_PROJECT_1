import csv
import io
import json

from app.models.schemas import AnalysisReport, HistoryItem

CSV_COLUMNS: list[str] = [
    "analysis_id",
    "signal_name",
    "created_at",
    "predicted",
    "confidence",
    "snr_db",
    "bandwidth_99_hz",
    "peak_freq_hz",
    "anomaly",
    "anomaly_score",
]


def export_history_csv(items: list[HistoryItem]) -> str:
    """Serialize analysis history rows to CSV with exact specification columns."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for item in items:
        writer.writerow(
            {
                "analysis_id": item.analysis_id,
                "signal_name": item.signal_name,
                "created_at": item.created_at.isoformat(),
                "predicted": item.predicted,
                "confidence": item.confidence,
                "snr_db": item.snr_db if item.snr_db is not None else "",
                "bandwidth_99_hz": item.bandwidth_99_hz,
                "peak_freq_hz": item.peak_freq_hz,
                "anomaly": item.is_anomaly,
                "anomaly_score": item.anomaly_score,
            }
        )
    return buf.getvalue()


def export_history_json(reports: list[AnalysisReport]) -> str:
    """Serialize full AnalysisReport list as JSON."""
    payload = [r.model_dump(mode="json") for r in reports]
    return json.dumps(payload, indent=2)
