import io
import time

import numpy as np
from fastapi.testclient import TestClient

from app.dsp.fft import compute_fft_spectrum, compute_welch_psd
from app.dsp.filtering import butterworth_filter
from app.dsp.generators import generate
from app.dsp.metrics import compute_signal_metrics
from app.main import app

client = TestClient(app)


def test_complex_tone_peak_and_negative_frequency() -> None:
    fs = 1_000_000.0
    n = 16384
    t = np.arange(n, dtype=np.float64) / fs

    # Positive tone at +100 kHz
    pos_tone = np.exp(1j * 2.0 * np.pi * 100_000.0 * t).astype(np.complex64)
    metrics_pos = compute_signal_metrics(pos_tone, fs=fs)
    bin_width = fs / min(4096, n)
    assert abs(metrics_pos.peak_freq_hz - 100_000.0) <= bin_width

    # Negative tone at -150 kHz (verifies fftshift preserves sign)
    neg_tone = np.exp(1j * 2.0 * np.pi * (-150_000.0) * t).astype(np.complex64)
    metrics_neg = compute_signal_metrics(neg_tone, fs=fs)
    assert abs(metrics_neg.peak_freq_hz - (-150_000.0)) <= bin_width

    # Constant-envelope tone has PAPR ~ 0 dB and low spectral entropy
    assert abs(metrics_pos.papr_db) < 0.2
    assert metrics_pos.spectral_entropy < 0.25


def test_two_tone_resolution() -> None:
    fs = 1_000_000.0
    n = 16384
    t = np.arange(n, dtype=np.float64) / fs
    iq = (
        np.exp(1j * 2.0 * np.pi * 100_000.0 * t) + np.exp(1j * 2.0 * np.pi * 150_000.0 * t)
    ).astype(np.complex64)
    freqs, mag_db = compute_fft_spectrum(iq, fs=fs)
    idx_100 = int(np.argmin(np.abs(freqs - 100_000.0)))
    idx_150 = int(np.argmin(np.abs(freqs - 150_000.0)))
    idx_mid = int(np.argmin(np.abs(freqs - 125_000.0)))
    assert mag_db[idx_100] - mag_db[idx_mid] > 20.0
    assert mag_db[idx_150] - mag_db[idx_mid] > 20.0


def test_white_noise_high_entropy() -> None:
    iq, _ = generate("Noise", snr_db=0.0, num_samples=16384, sample_rate_hz=1_000_000.0, seed=42)
    metrics = compute_signal_metrics(iq, fs=1_000_000.0)
    assert metrics.spectral_entropy > 0.90


def test_snr_estimate_tone_in_noise() -> None:
    fs = 1_000_000.0
    n = 32768
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(7)
    clean = np.exp(1j * 2.0 * np.pi * 120_000.0 * t)

    for target_snr in (0.0, 10.0, 20.0):
        noise_std = np.sqrt(1.0 / (2.0 * 10.0 ** (target_snr / 10.0)))
        noise = noise_std * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        iq = (clean + noise).astype(np.complex64)
        metrics = compute_signal_metrics(iq, fs=fs)
        assert metrics.snr_db is not None
        assert abs(metrics.snr_db - target_snr) < 3.0


def test_known_bandwidth_and_filtering() -> None:
    fs = 1_000_000.0
    iq, _ = generate("Noise", snr_db=0.0, num_samples=16384, sample_rate_hz=fs, seed=11)
    filtered = butterworth_filter(iq, fs=fs, btype="lowpass", cutoff_hz=100_000.0, order=6)
    _, psd_raw, _ = compute_welch_psd(iq, fs=fs)
    freqs, psd_filt, _ = compute_welch_psd(filtered, fs=fs)

    # Stopband (> 200 kHz) should be strongly attenuated
    stop_mask = np.abs(freqs) > 200_000.0
    pass_mask = np.abs(freqs) < 50_000.0
    assert float(np.mean(psd_filt[pass_mask])) > float(np.mean(psd_filt[stop_mask])) * 100.0
    assert float(np.mean(psd_raw[stop_mask])) > float(np.mean(psd_filt[stop_mask])) * 50.0


def test_dsp_endpoints_and_1m_performance() -> None:
    # Create a 1M-sample signal (~8 MB .npy) and check all DSP plot endpoints < 2 s
    n = 1_000_000
    t = np.arange(n, dtype=np.float32) / 1_000_000.0
    iq = np.exp(1j * 2.0 * np.pi * 200_000.0 * t).astype(np.complex64)
    buf = io.BytesIO()
    np.save(buf, iq, allow_pickle=False)
    buf.seek(0)

    up = client.post(
        "/api/signals/upload",
        files={"file": ("perf_1m.npy", buf, "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert up.status_code == 200
    sid = up.json()["id"]

    try:
        for path, check_fn in [
            (
                f"/api/signals/{sid}/waveform",
                lambda d: len(d["time_s"]) <= 5000 and len(d["i"]) == len(d["time_s"]),
            ),
            (
                f"/api/signals/{sid}/spectrum",
                lambda d: len(d["freq_hz"]) <= 2048 and len(d["psd_db"]) == len(d["freq_hz"]),
            ),
            (
                f"/api/signals/{sid}/spectrogram?nperseg=256&overlap=0.5",
                lambda d: len(d["time_s"]) <= 400 and len(d["freq_hz"]) <= 512,
            ),
            (
                f"/api/signals/{sid}/constellation",
                lambda d: len(d["i"]) <= 4000 and len(d["q"]) == len(d["i"]),
            ),
        ]:
            t0 = time.perf_counter()
            resp = client.get(path)
            elapsed = time.perf_counter() - t0
            assert resp.status_code == 200, resp.text
            assert check_fn(resp.json())
            assert elapsed < 2.0, f"{path} took {elapsed:.2f}s"
    finally:
        client.delete(f"/api/signals/{sid}")
