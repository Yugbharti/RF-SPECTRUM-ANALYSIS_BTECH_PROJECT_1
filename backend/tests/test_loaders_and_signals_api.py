import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)


def _sample_iq(n: int = 2048) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / 1_000_000.0
    return np.exp(1j * 2.0 * np.pi * 100_000.0 * t).astype(np.complex64)


def test_upload_all_supported_formats_and_delete() -> None:
    iq = _sample_iq(2048)
    created_ids: list[str] = []

    # 1. .npy (1D complex64)
    buf_npy = io.BytesIO()
    np.save(buf_npy, iq, allow_pickle=False)
    buf_npy.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("tone.npy", buf_npy, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["file_format"] == "npy"
    assert meta["num_samples"] == 2048
    created_ids.append(meta["id"])

    # 2. .npz (with fs and center_freq)
    buf_npz = io.BytesIO()
    np.savez(buf_npz, iq=iq, fs=np.array(2_000_000.0), center_freq=np.array(433_920_000.0))
    buf_npz.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("capture.npz", buf_npz, "application/octet-stream")},
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["file_format"] == "npz"
    assert meta["sample_rate_hz"] == 2_000_000.0
    assert meta["center_freq_hz"] == 433_920_000.0
    created_ids.append(meta["id"])

    # 3. .csv
    df = pd.DataFrame({"I": iq.real, "Q": iq.imag})
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("iq_data.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"sample_rate_hz": "500000"},
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["file_format"] == "csv"
    assert meta["num_samples"] == 2048
    created_ids.append(meta["id"])

    # 4. .complex64
    raw_bytes = iq.astype("<c8").tobytes()
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("raw.complex64", io.BytesIO(raw_bytes), "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["file_format"] == "complex64"
    assert meta["num_samples"] == 2048
    created_ids.append(meta["id"])

    # Verify list & get & delete
    list_resp = client.get("/api/signals")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] >= 4

    for sid in created_ids:
        get_resp = client.get(f"/api/signals/{sid}")
        assert get_resp.status_code == 200
        del_resp = client.delete(f"/api/signals/{sid}")
        assert del_resp.status_code == 200
        assert client.get(f"/api/signals/{sid}").status_code == 404


def test_upload_validation_rejections(monkeypatch: pytest.MonkeyPatch) -> None:
    iq = _sample_iq(2048)

    # Bad extension
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("bad.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "unsupported_extension"

    # NaN data
    iq_nan = iq.copy()
    iq_nan[10] = np.nan + 0j
    buf_nan = io.BytesIO()
    np.save(buf_nan, iq_nan, allow_pickle=False)
    buf_nan.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("nan.npy", buf_nan, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "non_finite_samples"

    # Too short
    buf_short = io.BytesIO()
    np.save(buf_short, _sample_iq(256), allow_pickle=False)
    buf_short.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("short.npy", buf_short, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "signal_too_short"

    # Missing sample rate
    buf_no_fs = io.BytesIO()
    np.save(buf_no_fs, iq, allow_pickle=False)
    buf_no_fs.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("nofs.npy", buf_no_fs, "application/octet-stream")},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "invalid_sample_rate"

    # Oversized file (monkeypatch max_upload_mb to 0 -> 0 bytes limit)
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    buf_big = io.BytesIO()
    np.save(buf_big, iq, allow_pickle=False)
    buf_big.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("big.npy", buf_big, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "file_too_large"


def test_path_traversal_filename_is_sanitized() -> None:
    iq = _sample_iq(1024)
    buf = io.BytesIO()
    np.save(buf, iq, allow_pickle=False)
    buf.seek(0)
    resp = client.post(
        "/api/signals/upload",
        files={"file": ("../../etc/passwd.npy", buf, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "passwd"
    # Stored file must be inside DATA_DIR/uploads with SHA-256 filename
    sha = data["file_sha256"]
    assert sha is not None and len(sha) == 64
    stored_files = list(Path(settings.uploads_dir).glob(f"{sha}.npy"))
    assert len(stored_files) == 1
    client.post(f"/api/signals/{data['id']}/purge")


def test_generate_and_samples_endpoints() -> None:
    # Generate
    gen_resp = client.post(
        "/api/signals/generate",
        json={
            "modulation": "QPSK",
            "snr_db": 12.0,
            "num_samples": 4096,
            "sample_rate_hz": 1_000_000.0,
            "seed": 42,
            "extra": "none",
        },
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen_meta = gen_resp.json()
    assert gen_meta["source"] == "generated"
    assert gen_meta["true_label"] == "QPSK"
    client.delete(f"/api/signals/{gen_meta['id']}")

    # Samples list & load
    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    samples_list = samples_resp.json()
    assert len(samples_list) == 10
    first_name = samples_list[0]["name"]

    load_resp = client.post(f"/api/samples/{first_name}/load")
    assert load_resp.status_code == 200
    loaded_meta = load_resp.json()
    assert loaded_meta["source"] == "sample"
    assert loaded_meta["name"] == first_name
    client.delete(f"/api/signals/{loaded_meta['id']}")
