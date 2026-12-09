from typing import Any

import numpy as np
from scipy import signal

from app.dsp.preprocessing import normalize_power


def _rrc_filter(sps: int, beta: float, span: int) -> np.ndarray:
    """Generate a unit-energy Root-Raised-Cosine (RRC) FIR filter."""
    n_taps = span * sps + 1
    t = (np.arange(n_taps) - (n_taps - 1) / 2.0) / float(sps)
    h = np.zeros_like(t, dtype=np.float64)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 + beta * (4.0 / np.pi - 1.0)
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-9:
            term1 = (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
            term2 = (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            h[idx] = (beta / np.sqrt(2.0)) * (term1 + term2)
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(
                np.pi * ti * (1.0 + beta)
            )
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den

    norm = np.sqrt(np.sum(h**2))
    if norm > 0:
        h /= norm
    return h


def _constellation_symbols(modulation: str, n_sym: int, rng: np.random.Generator) -> np.ndarray:
    """Generate unit-average-power constellation symbols."""
    if modulation == "BPSK":
        bits = rng.integers(0, 2, size=n_sym)
        return (2.0 * bits - 1.0).astype(np.complex128)
    if modulation == "QPSK":
        idx = rng.integers(0, 4, size=n_sym)
        angles = np.pi / 4.0 + idx * (np.pi / 2.0)
        return np.exp(1j * angles)
    if modulation == "8PSK":
        idx = rng.integers(0, 8, size=n_sym)
        angles = idx * (np.pi / 4.0)
        return np.exp(1j * angles)
    if modulation == "16QAM":
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        i_vals = rng.choice(levels, size=n_sym)
        q_vals = rng.choice(levels, size=n_sym)
        syms = i_vals + 1j * q_vals
        return syms / np.sqrt(10.0)
    raise ValueError(f"Unsupported digital modulation: {modulation}")


def _random_message(
    num_samples: int, fs: float, rng: np.random.Generator
) -> tuple[np.ndarray, list[float]]:
    """Sum of 1-3 random audio-like tones scaled to sample rate, normalized to [-1, 1]."""
    n_tones = int(rng.integers(1, 4))
    t = np.arange(num_samples, dtype=np.float64) / fs
    scale = fs / 1_000_000.0
    f_low = max(50.0, 200.0 * scale)
    f_high = min(0.1 * fs, 5_000.0 * scale)
    if f_high <= f_low:
        f_high = f_low * 2.0

    freqs = rng.uniform(f_low, f_high, size=n_tones).tolist()
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_tones)
    amps = rng.uniform(0.4, 1.0, size=n_tones)

    msg = np.zeros(num_samples, dtype=np.float64)
    for amp, freq, phase in zip(amps, freqs, phases, strict=True):
        msg += amp * np.sin(2.0 * np.pi * freq * t + phase)

    max_abs = float(np.max(np.abs(msg)))
    if max_abs > 0:
        msg /= max_abs
    return msg, [round(float(f), 2) for f in freqs]


def _generate_clean_signal(
    modulation: str,
    num_samples: int,
    fs: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate clean unit-average-power complex64 signal for the requested class."""
    n = np.arange(num_samples, dtype=np.float64)
    params: dict[str, Any] = {
        "modulation": modulation,
        "sample_rate_hz": fs,
        "num_samples": num_samples,
    }

    if modulation == "Noise":
        noise = (
            rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        ) / np.sqrt(2.0)
        return normalize_power(noise.astype(np.complex64)), params

    if modulation == "AM":
        msg, tone_freqs = _random_message(num_samples, fs, rng)
        mod_index = float(rng.uniform(0.3, 0.9))
        f_c = float(rng.uniform(-0.15 * fs, 0.15 * fs))
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        iq = (1.0 + mod_index * msg) * np.exp(1j * (2.0 * np.pi * f_c * n / fs + phase0))
        params.update(
            {
                "mod_index": round(mod_index, 4),
                "carrier_offset_hz": round(f_c, 2),
                "tone_freqs_hz": tone_freqs,
            }
        )
        return normalize_power(iq.astype(np.complex64)), params

    if modulation == "FM":
        msg, tone_freqs = _random_message(num_samples, fs, rng)
        f_dev = float(rng.uniform(0.02 * fs, 0.12 * fs))
        f_c = float(rng.uniform(-0.12 * fs, 0.12 * fs))
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        phi = 2.0 * np.pi * f_dev * np.cumsum(msg) / fs
        iq = np.exp(1j * (phi + 2.0 * np.pi * f_c * n / fs + phase0))
        params.update(
            {
                "freq_dev_hz": round(f_dev, 2),
                "carrier_offset_hz": round(f_c, 2),
                "tone_freqs_hz": tone_freqs,
            }
        )
        return normalize_power(iq.astype(np.complex64)), params

    if modulation in {"BPSK", "QPSK", "8PSK", "16QAM"}:
        sps = int(rng.choice([4, 8, 16]))
        beta = float(rng.uniform(0.2, 0.5))
        span = int(rng.integers(8, 11))
        timing_offset = int(rng.integers(0, sps))

        n_sym = int(np.ceil((num_samples + timing_offset) / sps)) + span + 2
        syms = _constellation_symbols(modulation, n_sym, rng)

        upsampled = np.zeros(n_sym * sps, dtype=np.complex128)
        upsampled[::sps] = syms
        rrc = _rrc_filter(sps=sps, beta=beta, span=span)
        shaped = signal.lfilter(rrc, [1.0], upsampled)

        delay = (len(rrc) - 1) // 2 + timing_offset
        iq = shaped[delay : delay + num_samples]
        if len(iq) < num_samples:
            iq = np.pad(iq, (0, num_samples - len(iq)))

        sign = -1.0 if rng.random() < 0.5 else 1.0
        cfo = float(sign * rng.uniform(0.02 * fs, 0.05 * fs))
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        iq = iq * np.exp(1j * (2.0 * np.pi * cfo * n / fs + phase0))

        params.update(
            {
                "sps": sps,
                "rolloff": round(beta, 4),
                "span_symbols": span,
                "carrier_offset_hz": round(cfo, 2),
                "timing_offset_samples": timing_offset,
            }
        )
        return normalize_power(iq.astype(np.complex64)), params

    raise ValueError(f"Unknown modulation: {modulation}")


def _inject_anomaly(
    iq: np.ndarray,
    extra: str,
    fs: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Inject an anomaly into a signal whose clean power is ~1.0."""
    if extra == "none":
        return iq, {}

    num_samples = len(iq)
    n = np.arange(num_samples, dtype=np.float64)
    out = iq.astype(np.complex128).copy()

    if extra == "cw_spur":
        spur_db = float(rng.uniform(10.0, 25.0))
        spur_amp = 10.0 ** (spur_db / 20.0)
        spur_freq = float(rng.uniform(-0.42 * fs, 0.42 * fs))
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
        spur = spur_amp * np.exp(1j * (2.0 * np.pi * spur_freq * n / fs + phase0))
        out += spur
        return out.astype(np.complex64), {
            "anomaly_type": "cw_spur",
            "spur_power_db": round(spur_db, 2),
            "spur_freq_hz": round(spur_freq, 2),
        }

    if extra == "burst":
        frac = float(rng.uniform(0.05, 0.20))
        burst_len = max(16, int(round(frac * num_samples)))
        start = int(rng.integers(0, max(1, num_samples - burst_len)))
        end = start + burst_len
        burst_db = float(rng.uniform(12.0, 22.0))
        burst_amp = 10.0 ** (burst_db / 20.0)
        burst_sig = (
            burst_amp
            * (rng.standard_normal(burst_len) + 1j * rng.standard_normal(burst_len))
            / np.sqrt(2.0)
        )
        out[start:end] += burst_sig
        return out.astype(np.complex64), {
            "anomaly_type": "burst",
            "burst_start": start,
            "burst_end": end,
            "burst_power_db": round(burst_db, 2),
        }

    if extra == "wideband_jammer":
        jam_db = float(rng.uniform(10.0, 20.0))
        jam_amp = 10.0 ** (jam_db / 20.0)
        jammer = (
            jam_amp
            * (rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples))
            / np.sqrt(2.0)
        )
        out += jammer
        return out.astype(np.complex64), {
            "anomaly_type": "wideband_jammer",
            "jammer_power_db": round(jam_db, 2),
        }

    raise ValueError(f"Unknown anomaly injection type: {extra}")


def generate(
    modulation: str,
    snr_db: float,
    num_samples: int = 8192,
    sample_rate_hz: float = 1_000_000.0,
    seed: int | None = None,
    extra: str = "none",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Generate a synthetic complex64 IQ recording.

    The clean signal is normalized to unit average power before adding complex AWGN
    so that total signal power / total noise power equals `snr_db`.
    """
    actual_seed = (
        int(seed) if seed is not None else int(np.random.SeedSequence().entropy % (2**31 - 1))
    )
    rng = np.random.default_rng(actual_seed)

    clean_iq, params = _generate_clean_signal(
        modulation=modulation,
        num_samples=num_samples,
        fs=sample_rate_hz,
        rng=rng,
    )
    params["seed"] = actual_seed
    params["snr_db"] = float(snr_db)
    params["extra"] = extra

    if modulation == "Noise":
        noisy_iq = clean_iq
    else:
        snr_linear = 10.0 ** (float(snr_db) / 10.0)
        noise_std = np.sqrt(1.0 / (2.0 * snr_linear))
        awgn = noise_std * (
            rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        )
        noisy_iq = (clean_iq.astype(np.complex128) + awgn).astype(np.complex64)

    final_iq, anomaly_params = _inject_anomaly(
        iq=noisy_iq,
        extra=extra,
        fs=sample_rate_hz,
        rng=rng,
    )
    params.update(anomaly_params)
    return final_iq.astype(np.complex64), params
