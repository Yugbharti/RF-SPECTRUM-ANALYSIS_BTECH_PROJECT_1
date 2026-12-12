"""Tests for RadioML 2016.10A conversion, short-window features, splits, and windowed inference."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.core.config import settings
from app.dsp.generators import generate
from app.ml.classifier import load_model_and_meta, predict_modulation
from app.ml.features import FEATURE_NAMES, extract_features

DATA_DIR = settings.base_dir / "datasets" / "radioml2016a"
CARD_PATH = DATA_DIR / "DATASET_CARD.json"
SPLITS_PATH = DATA_DIR / "splits.json"


def test_short_window_128_features_deterministic_and_finite() -> None:
    iq, _ = generate("QPSK", snr_db=10.0, num_samples=128, sample_rate_hz=1_000_000.0, seed=11)
    f1 = extract_features(iq, fs=1.0)
    f2 = extract_features(iq * 7.5, fs=1.0)
    assert f1.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not SPLITS_PATH.exists(), reason="RadioML splits.json not present locally")
def test_radioml_splits_disjoint_and_complete() -> None:
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    tr = set(splits["train_idx"])
    va = set(splits["val_idx"])
    te = set(splits["test_idx"])
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert len(tr) + len(va) + len(te) == card["num_examples"]


def test_windowed_inference_and_no_signal_rule() -> None:
    _model, meta = load_model_and_meta("random_forest")
    iq, _ = generate("QPSK", snr_db=14.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=42)
    res = predict_modulation(iq, fs=1_000_000.0, model_name="random_forest")
    if meta.get("window_length") == 128:
        assert res.window_count == 32
        assert res.window_votes is not None
        assert sum(res.window_votes.values()) == 32
        assert res.dataset_provenance is not None

        # Pure AWGN should trigger "No signal detected" when Noise is not a RadioML class
        noise_iq, _ = generate(
            "Noise", snr_db=0.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=99
        )
        noise_res = predict_modulation(noise_iq, fs=1_000_000.0, model_name="random_forest")
        assert noise_res.predicted == "No signal detected"
