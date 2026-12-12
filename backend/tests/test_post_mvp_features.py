"""Tests for Post-MVP features: Filtering, Multi-Signal, Ollama fallback, PDF, and 1D-CNN."""

from unittest.mock import patch

import numpy as np

from app.core.config import settings
from app.dsp.filtering import apply_optional_filter, notch_filter
from app.dsp.generators import generate
from app.models.schemas import (
    AnomalyResult,
    ClassificationResult,
    ClassProbability,
    SignalMetrics,
)
from app.services.report_service import generate_report_with_backend, render_report_pdf


def test_notch_and_optional_filtering():
    iq, _ = generate("QPSK", snr_db=15.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=7)
    t = np.arange(len(iq)) / 1_000_000.0
    cw = 0.8 * np.exp(1j * 2 * np.pi * 200_000.0 * t).astype(np.complex64)
    polluted = iq + cw

    notched = notch_filter(polluted, fs=1_000_000.0, notch_freq_hz=200_000.0, quality_factor=25.0)
    assert notched.dtype == np.complex64
    assert len(notched) == len(polluted)
    # Power at 200 kHz should drop significantly after notching
    p_before = float(np.mean(np.abs(polluted) ** 2))
    p_after = float(np.mean(np.abs(notched) ** 2))
    assert p_after < p_before

    bypass = apply_optional_filter(iq, fs=1_000_000.0, filter_type="none")
    assert np.allclose(bypass, iq)
    bp = apply_optional_filter(
        iq, fs=1_000_000.0, filter_type="bandpass", cutoff_low_hz=50_000.0, cutoff_high_hz=250_000.0
    )
    assert bp.dtype == np.complex64 and len(bp) == len(iq)


def _sample_report_objects():
    metrics = SignalMetrics(
        snr_db=14.5,
        snr_confidence="high",
        peak_freq_hz=1250.0,
        bandwidth_99_hz=185000.0,
        bandwidth_3db_hz=92000.0,
        signal_power_db=-0.2,
        mean_i=0.001,
        mean_q=-0.002,
        var_i=0.5,
        var_q=0.5,
        spectral_entropy=0.72,
        papr_db=5.4,
    )
    clf = ClassificationResult(
        model="hybrid_histgb",
        predicted="QPSK",
        confidence=0.92,
        probabilities=[ClassProbability(label="QPSK", probability=0.92)],
        top_features=[("cumulant_c40_abs", 0.18)],
        warnings=[],
    )
    anom = AnomalyResult(
        is_anomaly=False,
        score=0.28,
        threshold=0.63,
        contributing_features=[],
        disclaimer="Statistical deviation from training distribution.",
    )
    return metrics, clf, anom


def test_ollama_report_fallback_to_template():
    metrics, clf, anom = _sample_report_objects()
    with patch.object(settings, "use_ollama_reports", True), patch.object(
        settings, "ollama_base_url", "http://127.0.0.1:59999"
    ), patch.object(settings, "ollama_timeout_s", 0.2):
        summary, findings, backend_used = generate_report_with_backend(
            metrics=metrics, classification=clf, anomaly=anom, fs=1_000_000.0
        )
        assert backend_used == "template"
        assert "QPSK" in summary
        assert len(findings) >= 3


def test_per_signal_pdf_export():
    from datetime import UTC, datetime

    from app.models.schemas import AnalysisReport

    metrics, clf, anom = _sample_report_objects()
    report = AnalysisReport(
        id="rep-test-1",
        signal_id="sig-test-1",
        created_at=datetime.now(UTC),
        metrics=metrics,
        classification=clf,
        anomaly=anom,
        summary_text="Test QPSK summary.",
        findings=["Finding 1", "Finding 2"],
        report_backend="template",
    )
    pdf_bytes = render_report_pdf(report, signal_name="test_qpsk.npy", fs=1_000_000.0)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_cnn1d_and_hybrid_fusion_inference():
    from app.ml.classifier import predict_modulation

    iq, _ = generate("QPSK", snr_db=16.0, num_samples=2048, sample_rate_hz=1_000_000.0, seed=42)
    res_cnn = predict_modulation(iq, fs=1_000_000.0, model_name="cnn_1d", profile="cnn_1d")
    assert res_cnn.model == "cnn_1d"
    assert len(res_cnn.probabilities) == 11
    assert 0.0 <= res_cnn.confidence <= 1.0

    res_fus = predict_modulation(
        iq, fs=1_000_000.0, model_name="hybrid_fusion", profile="hybrid_fusion"
    )
    assert res_fus.model == "hybrid_fusion"
    assert len(res_fus.probabilities) == 11
    assert 0.0 <= res_fus.confidence <= 1.0


def test_post_mvp_api_endpoints_e2e():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    s1 = client.post(
        "/api/signals/generate",
        json={"modulation": "QPSK", "snr_db": 15.0, "num_samples": 4096, "seed": 901},
    )
    s2 = client.post(
        "/api/signals/generate",
        json={"modulation": "BPSK", "snr_db": 15.0, "num_samples": 4096, "seed": 902},
    )
    assert s1.status_code == 200 and s2.status_code == 200
    id1, id2 = s1.json()["id"], s2.json()["id"]

    try:
        # 1. Advanced filtering metrics endpoint
        fm = client.get(
            f"/api/signals/{id1}/filtered-metrics",
            params={"filter_type": "bandpass", "cutoff_low_hz": 50000, "cutoff_high_hz": 250000},
        )
        assert fm.status_code == 200
        assert "bandwidth_99_hz" in fm.json()

        # 2. Analyze with hybrid_fusion & export PDF
        an = client.post(f"/api/signals/{id1}/analyze?model=hybrid_fusion")
        assert an.status_code == 200
        assert an.json()["classification"]["model"] == "hybrid_fusion"

        pdf = client.get(f"/api/signals/{id1}/report?format=pdf")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"].startswith("application/pdf")
        assert pdf.content.startswith(b"%PDF-")

        # 3. Multi-signal analysis
        multi = client.post(
            "/api/multi-analyze",
            json={"signal_ids": [id1, id2], "model": "hybrid_fusion"},
        )
        assert multi.status_code == 200
        body = multi.json()
        assert body["aggregate"]["total_signals"] == 2
        assert len(body["entries"]) == 2
    finally:
        client.delete(f"/api/signals/{id1}")
        client.delete(f"/api/signals/{id2}")
