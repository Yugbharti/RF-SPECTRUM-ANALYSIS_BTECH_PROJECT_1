"""Tests for the `radioml_like` signal generator profile and calibration integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.dsp.generators import generate
from app.dsp.generators_radioml import (
    generate_radioml_like,
    get_radioml_classes,
    load_radioml_profile,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def test_radioml_like_determinism_dtype_and_length() -> None:
    iq1, p1 = generate_radioml_like("QPSK", snr_db=10.0, seed=42, num_samples=128)
    iq2, p2 = generate_radioml_like("QPSK", snr_db=10.0, seed=42, num_samples=128)
    assert iq1.dtype == np.complex64
    assert iq1.shape == (128,)
    assert np.all(np.isfinite(iq1))
    assert np.array_equal(iq1, iq2)
    assert p1["profile"] == "radioml_like"
    assert p1 == p2

    # Longer stream generation
    iq_long, _ = generate_radioml_like("BPSK", snr_db=12.0, seed=7, num_samples=4096)
    assert iq_long.dtype == np.complex64
    assert iq_long.shape == (4096,)
    assert abs(float(np.mean(np.abs(iq_long) ** 2)) - 1.0) < 0.05


def test_radioml_like_classes_match_dataset_card() -> None:
    card_path = ROOT / "backend" / "datasets" / "radioml2016a" / "DATASET_CARD.json"
    classes = get_radioml_classes()
    if card_path.exists():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        assert classes == card["classes"]
    assert "Noise" not in classes


def test_radioml_profile_loads_and_never_uses_test_split() -> None:
    profile = load_radioml_profile()
    assert profile["sample_rate_hz"] == 200_000.0
    assert profile["sps"] == 8

    profile_json = ROOT / "backend" / "app" / "dsp" / "radioml_profile.json"
    if profile_json.exists():
        data = json.loads(profile_json.read_text(encoding="utf-8"))
        assert data.get("test_split_used") is False
        assert data.get("splits_used") == ["train", "val"]

    cal_script = (ROOT / "scripts" / "calibrate_radioml_generator.py").read_text(encoding="utf-8")
    assert 'split"] == "test"' not in cal_script


def test_textbook_generator_unchanged() -> None:
    iq, params = generate("QPSK", snr_db=10.0, num_samples=4096, seed=42)
    assert iq.dtype == np.complex64
    assert len(iq) == 4096
    assert params["modulation"] == "QPSK"


def test_radioml_like_with_anomaly_injection_helper() -> None:
    from app.dsp.generators import _inject_anomaly

    iq, _ = generate_radioml_like("BPSK", snr_db=12.0, seed=42, num_samples=4096)
    out, meta = _inject_anomaly(iq, "cw_spur", 200_000.0, np.random.default_rng(42))
    assert out.dtype == np.complex64
    assert len(out) == 4096
    assert meta["anomaly_type"] == "cw_spur"
