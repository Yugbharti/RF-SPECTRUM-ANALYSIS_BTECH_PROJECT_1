from app.core.constants import ANOMALY_DISCLAIMER
from app.models.schemas import (
    AnalysisReport,
    AnomalyResult,
    ClassificationResult,
    SignalMetrics,
)

CLASS_DESCRIPTIONS: dict[str, str] = {
    "AM": "AM-like: amplitude-modulated envelope variations around a carrier",
    "FM": "FM-like: frequency-modulated constant-envelope phase variations",
    "BPSK": "BPSK-like: binary phase-shift keying (2-state phase transitions)",
    "QPSK": "QPSK-like: quadrature phase-shift keying (4-state phase constellation)",
    "8PSK": "8PSK-like: 8-ary phase-shift keying",
    "16QAM": (
        "16QAM-like: 16-state quadrature amplitude modulation (multi-level amplitude and phase)"
    ),
    "Noise": "Noise-like: broadband stochastic energy with no dominant coherent modulation",
}


def _snr_bucket(snr_db: float | None) -> str:
    if snr_db is None:
        return "undetected (no signal above noise threshold)"
    if snr_db < 0.0:
        return "very low (< 0 dB)"
    if snr_db < 10.0:
        return "low (0-10 dB)"
    if snr_db < 20.0:
        return "moderate (10-20 dB)"
    return "high (> 20 dB)"


def _bw_bucket(bw_hz: float, fs: float) -> str:
    ratio = bw_hz / max(fs, 1.0)
    if ratio < 0.10:
        return "narrowband"
    if ratio <= 0.40:
        return "medium-bandwidth"
    return "wideband"


def _conf_bucket(conf: float) -> str:
    if conf < 0.50:
        return "low"
    if conf <= 0.80:
        return "moderate"
    return "high"


def generate_report_text(
    metrics: SignalMetrics,
    classification: ClassificationResult,
    anomaly: AnomalyResult,
    fs: float,
) -> tuple[str, list[str]]:
    """Generate a deterministic, template-based summary (<= 3 sentences) and bullet findings."""
    pred = classification.predicted
    conf = classification.confidence
    conf_lbl = _conf_bucket(conf)
    snr_lbl = _snr_bucket(metrics.snr_db)
    bw_lbl = _bw_bucket(metrics.bandwidth_99_hz, fs)
    desc = CLASS_DESCRIPTIONS.get(pred, f"{pred}-like modulation characteristics")

    snr_str = f"{metrics.snr_db:.1f} dB" if metrics.snr_db is not None else "N/A"
    s1 = (
        f"The signal is classified as {pred} ({conf * 100:.1f}% {conf_lbl} confidence) "
        f"with {bw_lbl} occupancy ({metrics.bandwidth_99_hz / 1000.0:.1f} kHz 99% BW) "
        f"and {snr_lbl} estimated SNR ({snr_str})."
    )

    uncertain = conf < 0.50 or (metrics.snr_db is not None and metrics.snr_db < -10.0)
    if uncertain:
        s2 = "Because confidence or SNR is low, this classification should be treated as uncertain."
    elif len(classification.probabilities) >= 2 and (
        classification.probabilities[0].probability - classification.probabilities[1].probability
        < 0.15
    ):
        second = classification.probabilities[1]
        s2 = (
            f"The second candidate, {second.label} ({second.probability * 100:.1f}%), "
            f"is close in probability (< 15 percentage points gap)."
        )
    else:
        s2 = f"Signal characteristics align with {desc}."

    if anomaly.is_anomaly:
        top_names = ", ".join(f.name for f in anomaly.contributing_features[:3])
        s3 = (
            f"Anomaly detection flagged this signal as unusual (score {anomaly.score:.2f} "
            f"vs threshold {anomaly.threshold:.2f}), driven by {top_names}."
        )
    else:
        s3 = (
            f"Anomaly detection found no unusual deviation from the training distribution "
            f"(score {anomaly.score:.2f} < threshold {anomaly.threshold:.2f})."
        )

    summary_text = f"{s1} {s2} {s3}"

    findings: list[str] = [
        (
            f"Modulation estimate: {desc} "
            f"(model={classification.model}, confidence={conf * 100:.1f}%)."
        ),
        f"Estimated SNR: {snr_str} ({snr_lbl}, confidence={metrics.snr_confidence}).",
        (
            f"Spectral occupancy: 99% bandwidth is {metrics.bandwidth_99_hz / 1000.0:.2f} kHz "
            f"({bw_lbl}), peak offset at {metrics.peak_freq_hz / 1000.0:.2f} kHz, "
            f"spectral entropy {metrics.spectral_entropy:.3f}."
        ),
        (
            f"Power & envelope: relative power {metrics.signal_power_db:.2f} dB, "
            f"PAPR {metrics.papr_db:.2f} dB."
        ),
    ]

    if len(classification.probabilities) >= 2 and (
        classification.probabilities[0].probability - classification.probabilities[1].probability
        < 0.15
    ):
        second = classification.probabilities[1]
        findings.append(
            f"Close runner-up class: {second.label} at {second.probability * 100:.1f}% probability."
        )

    for warn in classification.warnings:
        findings.append(f"Warning: {warn}")

    top_contrib = ", ".join(
        f"{f.name} (z={f.z_score:+.2f})" for f in anomaly.contributing_features[:3]
    )
    if anomaly.is_anomaly:
        findings.append(
            f"Anomaly flagged (score {anomaly.score:.3f} >= {anomaly.threshold:.3f}); "
            f"top deviating features: {top_contrib}. {ANOMALY_DISCLAIMER}"
        )
    else:
        findings.append(
            f"Anomaly status: normal (score {anomaly.score:.3f} < {anomaly.threshold:.3f}); "
            f"largest deviations: {top_contrib}. {ANOMALY_DISCLAIMER}"
        )

    return summary_text, findings


def render_report_markdown(
    report: AnalysisReport,
    signal_name: str,
    fs: float,
) -> str:
    """Render an AnalysisReport as downloadable Markdown."""
    snr_str = f"{report.metrics.snr_db:.2f} dB" if report.metrics.snr_db is not None else "N/A"
    lines = [
        f"# RF Signal Analysis Report: {signal_name}",
        "",
        f"- **Report ID:** `{report.id}`",
        f"- **Signal ID:** `{report.signal_id}`",
        f"- **Created:** `{report.created_at.isoformat()}`",
        f"- **Sample Rate:** {fs / 1e6:.3f} MHz",
        "",
        "## Executive Summary",
        "",
        report.summary_text,
        "",
        "## Key Findings",
        "",
        *[f"- {item}" for item in report.findings],
        "",
        "## Signal Quality Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Estimated SNR | {snr_str} ({report.metrics.snr_confidence}) |",
        f"| Peak Frequency Offset | {report.metrics.peak_freq_hz:.2f} Hz |",
        f"| Occupied Bandwidth (99%) | {report.metrics.bandwidth_99_hz:.2f} Hz |",
        f"| -3 dB Bandwidth | {report.metrics.bandwidth_3db_hz:.2f} Hz |",
        f"| Relative Signal Power | {report.metrics.signal_power_db:.2f} dB |",
        f"| PAPR | {report.metrics.papr_db:.2f} dB |",
        f"| Spectral Entropy | {report.metrics.spectral_entropy:.4f} |",
        "",
        "## Classification & Anomaly",
        "",
        (
            f"- **Predicted Class:** {report.classification.predicted} "
            f"({report.classification.confidence * 100:.1f}%)"
        ),
        (
            f"- **Anomaly Flagged:** {'Yes' if report.anomaly.is_anomaly else 'No'} "
            f"(score {report.anomaly.score:.4f} / threshold {report.anomaly.threshold:.4f})"
        ),
        f"- **Disclaimer:** {report.anomaly.disclaimer}",
        "",
        (
            "> *Estimates, not calibrated measurements. "
            "Classification model trained on synthetic IQ data.*"
        ),
    ]
    return "\n".join(lines) + "\n"
