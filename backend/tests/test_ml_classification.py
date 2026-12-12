from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.dsp.generators import generate
from app.main import app
from app.ml.classifier import load_model_and_meta, predict_modulation, save_model_with_metadata
from app.ml.dataset import build_synthetic_dataset, split_dataset_by_recording
from app.ml.features import FEATURE_NAMES, extract_features

client = TestClient(app)


def test_feature_vector_length_and_invariances() -> None:
    iq, _ = generate("16QAM", snr_db=15.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=42)
    f_base = extract_features(iq, fs=1_000_000.0)
    assert f_base.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f_base))

    # Constant amplitude scaling invariance
    f_scaled = extract_features(iq * 7.5, fs=1_000_000.0)
    assert np.allclose(f_base, f_scaled, atol=1e-4)

    # Constant phase rotation invariance (amplitude + cumulant magnitudes)
    f_rotated = extract_features(iq * np.exp(1j * 1.2345), fs=1_000_000.0)
    # Indices 0..5 (amplitude) and 9..12 (cumulant magnitudes)
    assert np.allclose(f_base[:6], f_rotated[:6], atol=1e-4)
    assert np.allclose(f_base[9:13], f_rotated[9:13], atol=1e-4)


def test_dataset_split_no_leakage(tmp_path: Path) -> None:
    df = build_synthetic_dataset(
        samples_per_class=20,
        num_samples=2048,
        seed=123,
        output_path=tmp_path / "mini.csv",
    )
    train_df, val_df, test_df = split_dataset_by_recording(df, seed=123)
    train_ids = set(train_df["recording_id"])
    val_ids = set(val_df["recording_id"])
    test_ids = set(test_df["recording_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(df)


def test_missing_model_returns_503(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    load_model_and_meta.cache_clear()
    monkeypatch.setattr(settings, "trained_models_dir", tmp_path)

    gen = client.post(
        "/api/signals/generate",
        json={"modulation": "BPSK", "snr_db": 10.0, "num_samples": 2048, "seed": 9},
    )
    assert gen.status_code == 200
    sid = gen.json()["id"]
    try:
        resp = client.post(f"/api/signals/{sid}/classify?model=random_forest")
        assert resp.status_code == 503
        assert resp.json()["code"] == "model_not_ready"

        m_resp = client.get("/api/models/metrics")
        assert m_resp.status_code == 503
    finally:
        client.delete(f"/api/signals/{sid}")
        load_model_and_meta.cache_clear()


def test_trained_model_roundtrip_and_predictions(tmp_path: Path) -> None:
    rf_path = settings.trained_models_dir / "random_forest.joblib"
    if not rf_path.exists():
        pytest.skip("Trained model not present yet; run `python -m app.ml.train` first.")

    model, meta = load_model_and_meta("random_forest")
    assert meta["feature_names"] == FEATURE_NAMES

    # Round-trip save/load to tmp_path
    save_model_with_metadata(
        model, "random_forest", dataset_size=100, metrics={}, models_dir=tmp_path
    )
    load_model_and_meta.cache_clear()
    loaded, _ = load_model_and_meta("random_forest", str(tmp_path))
    assert hasattr(loaded, "predict_proba")
    load_model_and_meta.cache_clear()

    # Fresh high-SNR predictions should produce valid calibrated distributions
    correct = 0
    total = 0
    for idx, cls in enumerate(["AM", "FM", "BPSK", "QPSK", "8PSK", "16QAM", "Noise"]):
        iq, _ = generate(cls, snr_db=15.0, num_samples=4096, seed=8000 + idx)
        res = predict_modulation(iq, fs=1_000_000.0, model_name="random_forest")
        assert abs(sum(p.probability for p in res.probabilities) - 1.0) < 0.02
        if res.predicted == cls:
            correct += 1
        total += 1
    if meta.get("dataset") == "DeepSig RadioML 2016.10A":
        assert meta["high_snr_metrics"]["accuracy"] >= 0.70
    else:
        assert correct / total >= 0.70
