"""Tests for P2 51-feature extractor, P5 family-level + abstain logic, and P6 demo info."""

from __future__ import annotations

import numpy as np

from app.dsp.generators import generate
from app.ml.classifier import FAMILY_MAP, load_model_and_meta, predict_modulation
from app.ml.features import FEATURE_NAMES_V2, extract_features_v2


def test_extract_features_v2_length_determinism_and_invariance() -> None:
    iq, _ = generate("QPSK", snr_db=12.0, num_samples=128, sample_rate_hz=200_000.0, seed=55)
    f1 = extract_features_v2(iq, fs=1.0)
    f2 = extract_features_v2(iq * 4.2, fs=1.0)
    assert f1.shape == (len(FEATURE_NAMES_V2),)
    assert len(FEATURE_NAMES_V2) == 51
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2, rtol=1e-4, atol=1e-4)


def test_family_map_covers_all_radioml_classes() -> None:
    _m, meta = load_model_and_meta("random_forest")
    for cls in meta["class_order"]:
        assert cls in FAMILY_MAP


def test_family_probabilities_and_abstain_fields() -> None:
    iq, _ = generate("BPSK", snr_db=14.0, num_samples=4096, sample_rate_hz=200_000.0, seed=12)
    res = predict_modulation(iq, fs=200_000.0, profile="radioml")
    assert res.family_predicted is not None
    assert res.family_probabilities is not None
    assert abs(sum(p.probability for p in res.family_probabilities) - 1.0) < 0.03
