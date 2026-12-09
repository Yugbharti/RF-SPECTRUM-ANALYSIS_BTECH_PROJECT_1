import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

from app.core.constants import ANOMALY_DISCLAIMER, MODULATION_CLASSES
from app.main import app
from app.models.schemas import (
    AnomalyContributingFeature,
    AnomalyResult,
    ClassificationResult,
    ClassProbability,
    SignalMetrics,
)
from app.services.export_service import CSV_COLUMNS
from app.services.report_service import generate_report_text

client = TestClient(app)


@pytest.mark.parametrize("modulation", MODULATION_CLASSES)
def test_end_to_end_analyze_each_class(modulation: str) -> None:
    gen = client.post(
        "/api/signals/generate",
        json={
            "modulation": modulation,
            "snr_db": 15.0,
            "num_samples": 4096,
            "sample_rate_hz": 1_000_000.0,
            "seed": 500,
        },
    )
    assert gen.status_code == 200
    sid = gen.json()["id"]

    try:
        resp = client.post(f"/api/signals/{sid}/analyze")
        assert resp.status_code == 200, resp.text
        report = resp.json()
        assert report["signal_id"] == sid
        assert report["anomaly"]["disclaimer"] == ANOMALY_DISCLAIMER
        assert report["classification"]["predicted"] in report["summary_text"]
        assert "BW" in report["summary_text"]
        assert "SNR" in report["summary_text"]
        assert len(report["findings"]) >= 4

        # Report JSON and Markdown endpoints
        rep_json = client.get(f"/api/signals/{sid}/report?format=json")
        assert rep_json.status_code == 200
        rep_md = client.get(f"/api/signals/{sid}/report?format=md")
        assert rep_md.status_code == 200
        assert "# RF Signal Analysis Report" in rep_md.text
        assert ANOMALY_DISCLAIMER in rep_md.text
    finally:
        client.delete(f"/api/signals/{sid}")


def test_report_text_adapts_to_confidence_and_runner_up() -> None:
    metrics = SignalMetrics(
        snr_db=8.0,
        snr_confidence="high",
        peak_freq_hz=10_000.0,
        bandwidth_99_hz=50_000.0,
        bandwidth_3db_hz=20_000.0,
        signal_power_db=-1.0,
        mean_i=0.0,
        mean_q=0.0,
        var_i=0.5,
        var_q=0.5,
        spectral_entropy=0.45,
        papr_db=3.2,
    )
    anomaly = AnomalyResult(
        is_anomaly=False,
        score=0.2,
        threshold=0.7,
        contributing_features=[
            AnomalyContributingFeature(name="papr_db", value=3.2, z_score=0.4),
        ],
        disclaimer=ANOMALY_DISCLAIMER,
    )

    low_conf = ClassificationResult(
        model="random_forest",
        predicted="QPSK",
        confidence=0.42,
        probabilities=[
            ClassProbability(label="QPSK", probability=0.42),
            ClassProbability(label="8PSK", probability=0.38),
        ],
        top_features=[],
        warnings=[],
    )
    summary_low, _ = generate_report_text(metrics, low_conf, anomaly, fs=1_000_000.0)
    assert "uncertain" in summary_low.lower()

    close_runner_up = ClassificationResult(
        model="random_forest",
        predicted="QPSK",
        confidence=0.55,
        probabilities=[
            ClassProbability(label="QPSK", probability=0.55),
            ClassProbability(label="8PSK", probability=0.43),
        ],
        top_features=[],
        warnings=[],
    )
    summary_close, findings_close = generate_report_text(
        metrics,
        close_runner_up,
        anomaly,
        fs=1_000_000.0,
    )
    assert "8PSK" in summary_close
    assert any("Close runner-up" in f for f in findings_close)


def test_history_exports_compare_stats_and_cascade_delete() -> None:
    s1 = client.post(
        "/api/signals/generate",
        json={"modulation": "AM", "snr_db": 15.0, "num_samples": 4096, "seed": 11},
    ).json()["id"]
    s2 = client.post(
        "/api/signals/generate",
        json={"modulation": "FM", "snr_db": 15.0, "num_samples": 4096, "seed": 22},
    ).json()["id"]

    try:
        a1 = client.post(f"/api/signals/{s1}/analyze").json()
        a2 = client.post(f"/api/signals/{s2}/analyze").json()

        # History
        hist = client.get("/api/history?limit=10")
        assert hist.status_code == 200
        hist_ids = {item["analysis_id"] for item in hist.json()["items"]}
        assert a1["id"] in hist_ids
        assert a2["id"] in hist_ids

        # CSV export exact columns
        csv_resp = client.get("/api/history/export?format=csv")
        assert csv_resp.status_code == 200
        reader = csv.DictReader(io.StringIO(csv_resp.text))
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)
        assert len(rows) >= 2

        # JSON export parseable
        json_resp = client.get("/api/history/export?format=json")
        assert json_resp.status_code == 200
        parsed = json.loads(json_resp.text)
        assert isinstance(parsed, list)
        assert len(parsed) >= 2

        # Compare two signals
        cmp_resp = client.post("/api/compare", json={"signal_ids": [s1, s2]})
        assert cmp_resp.status_code == 200
        assert len(cmp_resp.json()["signals"]) == 2

        # Stats
        stats_resp = client.get("/api/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["total_analyses"] >= 2
    finally:
        client.delete(f"/api/signals/{s1}")
        client.delete(f"/api/signals/{s2}")

    # Verify deleting signals removed their analyses
    hist_after = client.get("/api/history?limit=50").json()["items"]
    after_ids = {item["analysis_id"] for item in hist_after}
    assert a1["id"] not in after_ids
    assert a2["id"] not in after_ids
