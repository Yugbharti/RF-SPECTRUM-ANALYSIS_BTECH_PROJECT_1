import io
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services import object_storage

client = TestClient(app)


def test_large_50mb_complex64_upload_and_dsp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_storage, "is_object_storage_configured", lambda: False)
    # ~50 MB = 6,250,000 complex64 samples (8 bytes each = 50,000,000 bytes)
    n = 6_250_000
    t = np.arange(n, dtype=np.float32) / 1_000_000.0
    iq = np.exp(1j * 2.0 * np.pi * 125_000.0 * t).astype("<c8")
    raw_bytes = iq.tobytes()
    assert len(raw_bytes) == 50_000_000

    t0 = time.perf_counter()
    up = client.post(
        "/api/signals/upload",
        files={"file": ("large_50mb.complex64", io.BytesIO(raw_bytes), "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert up.status_code == 200, up.text
    meta = up.json()
    assert meta["num_samples"] == n
    sid = meta["id"]

    try:
        spec = client.get(f"/api/signals/{sid}/spectrum")
        assert spec.status_code == 200
        assert len(spec.json()["freq_hz"]) <= 2048

        sg = client.get(f"/api/signals/{sid}/spectrogram")
        assert sg.status_code == 200
        assert len(sg.json()["time_s"]) <= 400
        elapsed = time.perf_counter() - t0
        assert elapsed < 10.0, f"50 MB upload + DSP took {elapsed:.2f}s"
    finally:
        client.delete(f"/api/signals/{sid}")


def test_security_no_pickle_and_cors() -> None:
    app_dir = Path(settings.base_dir) / "app"
    for py_file in app_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "allow_pickle=True" not in content, f"Unsafe allow_pickle=True in {py_file}"

    resp = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
