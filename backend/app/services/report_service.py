import json
import urllib.error
import urllib.request

from fpdf import FPDF

from app.core.config import settings
from app.core.constants import ANOMALY_DISCLAIMER
from app.models.schemas import (
    AnalysisReport,
    AnomalyResult,
    ClassificationResult,
    SignalMetrics,
)

CLASS_DESCRIPTIONS: dict[str, str] = {
    "AM": "AM-like: amplitude-modulated envelope variations around a carrier",
    "AM-DSB": "AM-DSB-like: double-sideband amplitude modulation around a carrier",
    "AM-SSB": "AM-SSB-like: single-sideband amplitude modulation",
    "FM": "FM-like: frequency-modulated constant-envelope phase variations",
    "WBFM": "WBFM-like: wideband frequency modulation with constant envelope",
    "BPSK": "BPSK-like: binary phase-shift keying (2-state phase transitions)",
    "QPSK": "QPSK-like: quadrature phase-shift keying (4-state phase constellation)",
    "8PSK": "8PSK-like: 8-ary phase-shift keying",
    "16QAM": (
        "16QAM-like: 16-state quadrature amplitude modulation (multi-level amplitude and phase)"
    ),
    "QAM16": (
        "QAM16-like: 16-state quadrature amplitude modulation (multi-level amplitude and phase)"
    ),
    "QAM64": (
        "QAM64-like: 64-state quadrature amplitude modulation (dense multi-level constellation)"
    ),
    "CPFSK": "CPFSK-like: continuous-phase frequency-shift keying",
    "GFSK": "GFSK-like: Gaussian-filtered frequency-shift keying",
    "PAM4": "PAM4-like: 4-level pulse-amplitude modulation",
    "Noise": "Noise-like: broadband stochastic energy with no dominant coherent modulation",
    "No signal detected": "No coherent signal detected above the DSP noise floor",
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


def generate_report_with_backend(
    metrics: SignalMetrics,
    classification: ClassificationResult,
    anomaly: AnomalyResult,
    fs: float,
) -> tuple[str, list[str], str]:
    """Generate report text via Ollama when feature-flagged, otherwise deterministic template."""
    template_summary, template_findings = generate_report_text(
        metrics=metrics,
        classification=classification,
        anomaly=anomaly,
        fs=fs,
    )
    if not (settings.use_ollama_reports or settings.report_backend == "ollama"):
        return template_summary, template_findings, "template"

    snr_str = f"{metrics.snr_db:.2f} dB" if metrics.snr_db is not None else "N/A"
    prompt = (
        "You are an RF signal analyst. Write a concise 3-sentence technical summary using ONLY "
        "the exact telemetry below (do not invent any numbers):\n"
        f"- Predicted Modulation: {classification.predicted} "
        f"({classification.confidence * 100:.1f}%)\n"
        f"- Model: {classification.model}\n"
        f"- Estimated SNR: {snr_str}\n"
        f"- 99% Bandwidth: {metrics.bandwidth_99_hz / 1000.0:.2f} kHz\n"
        f"- PAPR: {metrics.papr_db:.2f} dB\n"
        f"- Anomaly Status: {'FLAGGED' if anomaly.is_anomaly else 'NORMAL'} "
        f"(score={anomaly.score:.3f}, threshold={anomaly.threshold:.3f})\n"
    )
    payload = json.dumps(
        {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{settings.ollama_base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=settings.ollama_timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("response", "")).strip()
            if len(text) >= 20:
                return text, template_findings, "ollama"
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass

    return template_summary, template_findings, "template"


def _latin1(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def render_report_pdf(
    report: AnalysisReport,
    signal_name: str,
    fs: float,
) -> bytes:
    """Render an individual AnalysisReport as a formatted PDF document."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_font("Times", "B", 15)
    pdf.cell(0, 8, _latin1("RF SPECTRUM INTELLIGENCE REPORT"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Times", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        5.5,
        _latin1(
            f"Signal: {signal_name}  |  Sample Rate: {fs / 1e6:.3f} MHz  |  "
            f"Report ID: {report.id}"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)
    pdf.set_draw_color(148, 163, 184)
    pdf.line(18, pdf.get_y(), 192, pdf.get_y())
    pdf.ln(5)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Times", "B", 12)
    pdf.cell(0, 6.5, _latin1("Executive Summary"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Times", "", 10.5)
    pdf.multi_cell(0, 5.8, _latin1(report.summary_text))
    pdf.ln(3)

    pdf.set_font("Times", "B", 12)
    pdf.cell(0, 6.5, _latin1("Key Findings"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Times", "", 10)
    for finding in report.findings:
        pdf.multi_cell(0, 5.4, _latin1(f"- {finding}"))
        pdf.ln(0.8)
    pdf.ln(3)

    pdf.set_font("Times", "B", 12)
    pdf.cell(
        0, 6.5, _latin1("Signal Quality & Classification Metrics"), new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(1.5)
    snr_str = f"{report.metrics.snr_db:.2f} dB" if report.metrics.snr_db is not None else "N/A"
    anom_lbl = "FLAGGED" if report.anomaly.is_anomaly else "NORMAL"
    rows = [
        (
            "Predicted Modulation",
            f"{report.classification.predicted} ({report.classification.confidence * 100:.1f}%)",
        ),
        ("Classifier Model", report.classification.model),
        ("Estimated SNR", f"{snr_str} ({report.metrics.snr_confidence})"),
        ("99% Occupied Bandwidth", f"{report.metrics.bandwidth_99_hz / 1000.0:.2f} kHz"),
        ("-3 dB Bandwidth", f"{report.metrics.bandwidth_3db_hz / 1000.0:.2f} kHz"),
        ("Peak Frequency Offset", f"{report.metrics.peak_freq_hz / 1000.0:.2f} kHz"),
        (
            "PAPR / Spectral Entropy",
            f"{report.metrics.papr_db:.2f} dB / {report.metrics.spectral_entropy:.4f}",
        ),
        (
            "Anomaly Status",
            f"{anom_lbl} ({report.anomaly.score:.3f} vs {report.anomaly.threshold:.3f})",
        ),
    ]
    pdf.set_font("Times", "", 9.8)
    for idx, (k, v) in enumerate(rows):
        pdf.set_fill_color(241, 245, 249) if idx % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        pdf.cell(64, 6.5, _latin1(k), border=1, fill=True)
        pdf.cell(110, 6.5, _latin1(v), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Times", "I", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(0, 4.8, _latin1(report.anomaly.disclaimer))

    return bytes(pdf.output())
