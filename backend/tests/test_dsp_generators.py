import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kurtosis

from app.core.constants import MODULATION_CLASSES
from app.dsp.generators import generate
from app.dsp.make_samples import build_samples


@pytest.mark.parametrize("modulation", MODULATION_CLASSES)
def test_generator_dtype_length_and_determinism(modulation: str) -> None:
    iq1, params1 = generate(
        modulation, snr_db=15.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=42
    )
    iq2, params2 = generate(
        modulation, snr_db=15.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=42
    )
    iq3, _ = generate(
        modulation, snr_db=15.0, num_samples=4096, sample_rate_hz=1_000_000.0, seed=43
    )

    assert iq1.dtype == np.complex64
    assert len(iq1) == 4096
    assert np.array_equal(iq1, iq2)
    assert params1 == params2
    assert not np.array_equal(iq1, iq3)
    assert np.all(np.isfinite(iq1))


@pytest.mark.parametrize("modulation", ["AM", "FM", "BPSK", "QPSK", "8PSK", "16QAM"])
def test_unit_power_before_noise(modulation: str) -> None:
    iq_high_snr, _ = generate(modulation, snr_db=40.0, num_samples=8192, seed=123)
    power = float(np.mean(np.abs(iq_high_snr) ** 2))
    assert abs(power - 1.0) < 0.05


@pytest.mark.parametrize("target_snr", [0.0, 10.0, 20.0])
def test_measured_snr_within_tolerance(target_snr: float) -> None:
    # Generate clean signal at seed 77, then compare against noisy signal at same seed
    clean, _ = generate("QPSK", snr_db=40.0, num_samples=16384, seed=77)
    noisy, _ = generate("QPSK", snr_db=target_snr, num_samples=16384, seed=77)
    # Approximate noise component by subtracting high-SNR signal (at 40 dB noise is 1e-4)
    # Even cleaner: verify total power == 1 + 10^(-SNR/10)
    expected_total_power = 1.0 + 10.0 ** (-target_snr / 10.0)
    measured_total_power = float(np.mean(np.abs(noisy) ** 2))
    # Cross-check noise power via difference with 40 dB reference
    noise_est = noisy.astype(np.complex128) - clean.astype(np.complex128)
    sig_power = float(np.mean(np.abs(clean) ** 2))
    noise_power = float(np.mean(np.abs(noise_est) ** 2))
    measured_snr_db = 10.0 * np.log10(sig_power / noise_power)
    assert abs(measured_snr_db - target_snr) < 1.0
    assert abs(measured_total_power - expected_total_power) < 0.15


def test_noise_class_gaussian_statistics() -> None:
    iq, _ = generate("Noise", snr_db=0.0, num_samples=32768, seed=99)
    assert abs(float(np.mean(iq.real))) < 0.05
    assert abs(float(np.mean(iq.imag))) < 0.05
    assert abs(float(np.var(iq.real)) - 0.5) < 0.05
    assert abs(float(np.var(iq.imag)) - 0.5) < 0.05
    # Excess kurtosis of Gaussian is ~0 (Pearson kurtosis ~3)
    assert abs(float(kurtosis(iq.real, fisher=True))) < 0.2
    assert abs(float(kurtosis(iq.imag, fisher=True))) < 0.2


def test_anomaly_injections() -> None:
    base, _ = generate("QPSK", snr_db=15.0, num_samples=8192, seed=55, extra="none")
    spur, p_spur = generate("QPSK", snr_db=15.0, num_samples=8192, seed=55, extra="cw_spur")
    burst, p_burst = generate("QPSK", snr_db=15.0, num_samples=8192, seed=55, extra="burst")
    jammer, p_jam = generate(
        "QPSK", snr_db=15.0, num_samples=8192, seed=55, extra="wideband_jammer"
    )

    assert p_spur["anomaly_type"] == "cw_spur"
    assert p_burst["anomaly_type"] == "burst"
    assert p_jam["anomaly_type"] == "wideband_jammer"
    assert float(np.mean(np.abs(spur) ** 2)) > float(np.mean(np.abs(base) ** 2)) * 5.0
    assert float(np.max(np.abs(burst) ** 2)) > float(np.max(np.abs(base) ** 2)) * 3.0
    assert float(np.mean(np.abs(jammer) ** 2)) > float(np.mean(np.abs(base) ** 2)) * 5.0


def test_make_samples_creates_manifest(tmp_path: Path) -> None:
    manifest = build_samples(output_dir=tmp_path)
    assert len(manifest) == 10
    manifest_file = tmp_path / "manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(loaded) == 10
    formats = {entry["file_format"] for entry in loaded}
    assert formats == {"npy", "npz", "csv", "complex64"}
    for entry in loaded:
        assert (tmp_path / entry["filename"]).exists()
