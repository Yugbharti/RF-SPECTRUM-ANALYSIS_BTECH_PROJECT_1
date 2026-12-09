import numpy as np
from fastapi.testclient import TestClient

from app.core.constants import ANOMALY_DISCLAIMER
from app.dsp.generators import generate
from app.main import app
from app.ml.anomaly import detect_anomalies

client = TestClient(app)


def test_anomaly_detection_flags_injected_anomalies_above_normal() -> None:
    normal_flags = 0
    n_normal = 20
    for i in range(n_normal):
        iq, _ = generate("QPSK", snr_db=12.0, num_samples=4096, seed=3000 + i, extra="none")
        res = detect_anomalies(iq, fs=1_000_000.0)
        assert 0.0 <= res.score <= 1.0
        assert res.disclaimer == ANOMALY_DISCLAIMER
        assert len(res.contributing_features) == 5
        if res.is_anomaly:
            normal_flags += 1

    anom_flags = 0
    n_anom = 15
    for idx, extra in enumerate(("cw_spur", "burst", "wideband_jammer")):
        for j in range(5):
            iq, _ = generate(
                "QPSK",
                snr_db=12.0,
                num_samples=4096,
                seed=4000 + idx * 10 + j,
                extra=extra,
            )
            res = detect_anomalies(iq, fs=1_000_000.0)
            if res.is_anomaly:
                anom_flags += 1

    assert anom_flags / n_anom > normal_flags / n_normal


def test_detect_anomalies_endpoint() -> None:
    gen = client.post(
        "/api/signals/generate",
        json={
            "modulation": "BPSK",
            "snr_db": 12.0,
            "num_samples": 4096,
            "seed": 42,
            "extra": "burst",
        },
    )
    assert gen.status_code == 200
    sid = gen.json()["id"]
    try:
        resp = client.post(f"/api/signals/{sid}/detect-anomalies")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["disclaimer"] == ANOMALY_DISCLAIMER
        assert isinstance(data["is_anomaly"], bool)
        assert np.isfinite(data["score"])
        assert len(data["contributing_features"]) >= 3
    finally:
        client.delete(f"/api/signals/{sid}")
