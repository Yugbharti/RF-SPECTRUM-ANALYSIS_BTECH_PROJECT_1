"""RadioML 2016.10A-aligned synthetic IQ generator (`radioml_like` profile).

Follows GNU Radio `generate_RML2016.10a.py` and `transmitters.py` specifications
documented in `docs/radioml-generator-spec.md`, with uncertain channel/envelope
parameters loaded from `radioml_profile.json` (calibrated on TRAIN/VAL splits only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from app.dsp.generators import _rrc_filter
from app.dsp.preprocessing import normalize_power


def _add_awgn(iq: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(np.abs(iq) ** 2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    noise = sigma * (rng.normal(size=len(iq)) + 1j * rng.normal(size=len(iq)))
    return (iq + noise).astype(np.complex64)

_DSP_DIR = Path(__file__).resolve().parent
_CARD_PATH = _DSP_DIR.parent.parent / "datasets" / "radioml2016a" / "DATASET_CARD.json"
_PROFILE_PATH = _DSP_DIR / "radioml_profile.json"

_DEFAULT_PROFILE: dict[str, Any] = {
    "sample_rate_hz": 200_000.0,
    "sps": 8,
    "excess_bw": 0.35,
    "gfsk_sensitivity": 0.1,
    "cpfsk_k": 0.5,
    "wbfm_max_dev_hz": 75_000.0,
    "wbfm_dev_scale": 0.35,
    "am_mod_index": 0.8,
    "amssb_scale": 0.15,
    "speech_pause_prob": 0.35,
    "cfo_max_hz": 500.0,
    "fading_enabled": True,
    "rician_k": 4.0,
    "snr_offset_db": 0.0,
}


def get_radioml_classes() -> list[str]:
    """Read class list dynamically from DATASET_CARD.json (never hard-coded)."""
    if _CARD_PATH.exists():
        card = json.loads(_CARD_PATH.read_text(encoding="utf-8"))
        return list(card["classes"])
    return [
        "8PSK",
        "AM-DSB",
        "AM-SSB",
        "BPSK",
        "CPFSK",
        "GFSK",
        "PAM4",
        "QAM16",
        "QAM64",
        "QPSK",
        "WBFM",
    ]


def load_radioml_profile() -> dict[str, Any]:
    if _PROFILE_PATH.exists():
        data = json.loads(_PROFILE_PATH.read_text(encoding="utf-8"))
        merged = dict(_DEFAULT_PROFILE)
        merged.update(data.get("params", data))
        return merged
    return dict(_DEFAULT_PROFILE)


def _radioml_constellation(modulation: str, n_sym: int, rng: np.random.Generator) -> np.ndarray:
    if modulation == "BPSK":
        return (2.0 * rng.integers(0, 2, size=n_sym) - 1.0).astype(np.complex128)
    if modulation == "QPSK":
        angles = np.pi / 4.0 + rng.integers(0, 4, size=n_sym) * (np.pi / 2.0)
        return np.exp(1j * angles)
    if modulation == "8PSK":
        angles = rng.integers(0, 8, size=n_sym) * (np.pi / 4.0)
        return np.exp(1j * angles)
    if modulation == "PAM4":
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / np.sqrt(5.0)
        return rng.choice(levels, size=n_sym).astype(np.complex128)
    if modulation == "QAM16":
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        syms = rng.choice(levels, size=n_sym) + 1j * rng.choice(levels, size=n_sym)
        return syms / np.sqrt(10.0)
    if modulation == "QAM64":
        levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float64)
        syms = rng.choice(levels, size=n_sym) + 1j * rng.choice(levels, size=n_sym)
        return syms / np.sqrt(42.0)
    raise ValueError(f"Unsupported linear digital modulation: {modulation}")


def _speech_like_message(
    n_samples: int,
    fs: float,
    pause_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthetic speech-like message: band-limited formants + syllable-rate envelope + pauses."""
    t = np.arange(n_samples, dtype=np.float64) / fs
    n_formants = int(rng.integers(2, 5))
    freqs = rng.uniform(300.0, 3400.0, size=n_formants)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_formants)
    amps = rng.uniform(0.3, 1.0, size=n_formants)
    carrier_msg = np.zeros(n_samples, dtype=np.float64)
    for a, f, ph in zip(amps, freqs, phases, strict=True):
        carrier_msg += a * np.sin(2.0 * np.pi * f * t + ph)

    # Syllable-rate amplitude modulation (3-6 Hz) + random pause gating
    syll_f = float(rng.uniform(3.0, 6.0))
    syll_env = 0.5 * (1.0 + np.sin(2.0 * np.pi * syll_f * t + float(rng.uniform(0, 2 * np.pi))))
    if rng.random() < pause_prob:
        # Insert a quiet pause over part of the stream
        p_len = int(rng.uniform(0.25, 0.7) * n_samples)
        p_start = int(rng.integers(0, max(1, n_samples - p_len)))
        syll_env[p_start : p_start + p_len] *= 0.05

    msg = carrier_msg * syll_env
    peak = float(np.max(np.abs(msg)))
    if peak > 1e-12:
        msg /= peak
    return msg


def _apply_radioml_channel(
    iq: np.ndarray,
    fs: float,
    snr_db: float,
    profile: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(iq)
    x = iq.astype(np.complex128)

    # 1. Rician multipath fading: delays=[0.0, 0.9, 1.7] samples, mags=[1.0, 0.8, 0.3], K=4
    if profile.get("fading_enabled", True):
        k_rician = float(profile.get("rician_k", 4.0))
        los_scale = np.sqrt(k_rician / (k_rician + 1.0))
        nlos_scale = np.sqrt(1.0 / (k_rician + 1.0))
        mags = np.array([1.0, 0.8, 0.3], dtype=np.float64)
        delays = [0, 1, 2]
        taps = np.zeros(3, dtype=np.complex128)
        for idx, m in enumerate(mags):
            los = los_scale * np.exp(1j * rng.uniform(0, 2 * np.pi)) if idx == 0 else 0.0
            nlos = nlos_scale * (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
            taps[idx] = m * (los + nlos)
        taps /= np.sqrt(np.sum(np.abs(taps) ** 2)) + 1e-12
        y = np.zeros(n, dtype=np.complex128)
        for d, tap in zip(delays, taps, strict=True):
            if d == 0:
                y += tap * x
            elif d < n:
                y[d:] += tap * x[:-d]
        x = y

    # 2. Sample-rate offset (small fractional time resampling, max ~50 Hz / 200 kHz)
    sro_hz = float(rng.uniform(-50.0, 50.0))
    if abs(sro_hz) > 1e-6:
        step = 1.0 + sro_hz / fs
        grid = np.arange(n, dtype=np.float64) * step
        grid = np.clip(grid, 0.0, float(n - 1))
        x_real = np.interp(grid, np.arange(n, dtype=np.float64), x.real)
        x_imag = np.interp(grid, np.arange(n, dtype=np.float64), x.imag)
        x = x_real + 1j * x_imag

    # 3. Carrier frequency offset (random initial offset + gentle drift within +-500 Hz at 200 kHz)
    cfo_max = float(profile.get("cfo_max_hz", 500.0))
    cfo_hz = float(rng.uniform(-cfo_max, cfo_max))
    t = np.arange(n, dtype=np.float64) / fs
    x = x * np.exp(1j * (2.0 * np.pi * cfo_hz * t + float(rng.uniform(0, 2 * np.pi))))

    # 4. Unit-power normalize before AWGN (unless AM-SSB near-zero-carrier mode), then add AWGN
    if float(np.mean(np.abs(x) ** 2)) > 0.05:
        x = normalize_power(x.astype(np.complex64)).astype(np.complex128)
        eff_snr = float(snr_db) + float(profile.get("snr_offset_db", 0.0))
        noisy = _add_awgn(x.astype(np.complex64), eff_snr, rng)
    else:
        # Low-energy AM-SSB in RML2016.10A: unit-power noise + weak analytic SSB residual
        eff_snr = float(snr_db) + float(profile.get("snr_offset_db", 0.0))
        noise_p = 1.0 / (10.0 ** (eff_snr / 10.0))
        sigma = np.sqrt(noise_p / 2.0)
        noise = sigma * (rng.normal(size=n) + 1j * rng.normal(size=n))
        noisy = (x + noise).astype(np.complex64)
    return noisy


def generate_radioml_like(
    modulation: str,
    snr_db: float,
    seed: int | None = None,
    num_samples: int = 128,
    sample_rate_hz: float | None = None,
    profile_override: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Generate deterministic complex64 IQ matching DeepSig RadioML 2016.10A characteristics.

    Synthesizes a longer stream (>= 1024 samples) and slices a random-offset window
    (128 samples by default) with L1-energy normalization when num_samples == 128.
    """
    classes = get_radioml_classes()
    if modulation not in classes:
        raise ValueError(f"Unsupported RadioML-like class '{modulation}'. Valid: {classes}")

    profile = dict(load_radioml_profile())
    if profile_override:
        profile.update(profile_override)

    rng = np.random.default_rng(seed)
    fs = float(sample_rate_hz or profile["sample_rate_hz"])
    sps = int(profile["sps"])
    ebw = float(profile["excess_bw"])

    stream_len = max(1024, int(num_samples) + 600)
    if modulation in {"BPSK", "QPSK", "8PSK", "PAM4", "QAM16", "QAM64"}:
        n_sym = int(np.ceil(stream_len / sps)) + 16
        syms = _radioml_constellation(modulation, n_sym, rng)
        up = np.zeros(n_sym * sps, dtype=np.complex128)
        up[::sps] = syms
        h_rrc = _rrc_filter(sps=sps, beta=ebw, span=11)
        shaped = signal.lfilter(h_rrc, 1.0, up)
        offset = 11 * sps
        clean = shaped[offset : offset + stream_len]
    elif modulation == "GFSK":
        n_bits = int(np.ceil(stream_len / sps)) + 12
        bits = 2.0 * rng.integers(0, 2, size=n_bits) - 1.0
        nrz = np.repeat(bits, sps)
        # Gaussian pulse-shaping filter (BT = 0.35)
        span_g = 4
        t_g = np.linspace(-span_g / 2.0, span_g / 2.0, span_g * sps + 1)
        alpha_g = np.sqrt(np.log(2.0) / 2.0) / ebw
        g_taps = np.exp(-((np.pi * t_g / alpha_g) ** 2))
        g_taps /= np.sum(g_taps)
        filtered = signal.lfilter(g_taps, 1.0, nrz)
        sens = float(profile["gfsk_sensitivity"])
        phase = np.cumsum(filtered) * sens
        clean = np.exp(1j * phase)[:stream_len]
    elif modulation == "CPFSK":
        n_bits = int(np.ceil(stream_len / sps)) + 12
        bits = 2.0 * rng.integers(0, 2, size=n_bits) - 1.0
        nrz = np.repeat(bits, sps)
        k_idx = float(profile["cpfsk_k"])
        phase = np.cumsum(nrz) * (np.pi * k_idx / float(sps))
        clean = np.exp(1j * phase)[:stream_len]
    elif modulation == "WBFM":
        msg = _speech_like_message(stream_len, fs, float(profile["speech_pause_prob"]), rng)
        kf = float(profile["wbfm_max_dev_hz"]) * float(profile["wbfm_dev_scale"])
        phase = 2.0 * np.pi * kf * np.cumsum(msg) / fs
        clean = np.exp(1j * phase)
    elif modulation == "AM-DSB":
        msg = _speech_like_message(stream_len, fs, float(profile["speech_pause_prob"]), rng)
        clean = (1.0 + float(profile["am_mod_index"]) * msg).astype(np.complex128)
    elif modulation == "AM-SSB":
        msg = _speech_like_message(stream_len, fs, float(profile["speech_pause_prob"]), rng)
        analytic = signal.hilbert(msg)
        # RadioML 2016.10A AM-SSB has very low carrier/signal energy relative to channel noise
        clean = (float(profile["amssb_scale"]) * analytic).astype(np.complex128)
    else:
        raise ValueError(f"Unhandled modulation: {modulation}")

    impaired = _apply_radioml_channel(clean, fs=fs, snr_db=snr_db, profile=profile, rng=rng)
    start = int(rng.integers(50, min(400, max(51, len(impaired) - num_samples))))
    window = impaired[start : start + num_samples].astype(np.complex64)

    if num_samples == 128:
        l1 = float(np.sum(np.abs(window)))
        if l1 > 1e-12:
            window = (window / l1).astype(np.complex64)
    else:
        window = normalize_power(window)

    params = {
        "profile": "radioml_like",
        "modulation": modulation,
        "snr_db": snr_db,
        "num_samples": num_samples,
        "sample_rate_hz": fs,
        "seed": seed,
        "calibrated_params": {
            "wbfm_dev_scale": profile["wbfm_dev_scale"],
            "am_mod_index": profile["am_mod_index"],
            "amssb_scale": profile["amssb_scale"],
            "speech_pause_prob": profile["speech_pause_prob"],
            "cfo_max_hz": profile["cfo_max_hz"],
            "rician_k": profile["rician_k"],
            "snr_offset_db": profile["snr_offset_db"],
        },
    }
    return window, params
