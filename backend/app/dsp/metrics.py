from typing import Literal

import numpy as np

from app.dsp.fft import compute_welch_psd
from app.models.schemas import SignalMetrics

_EPS = 1e-12


def compute_signal_metrics(iq: np.ndarray, fs: float, nperseg: int | None = None) -> SignalMetrics:
    """
    Compute RF signal quality and spectral metrics on a complex IQ array.

    Raw (un-normalized) IQ is used for power, mean, and variance; Welch PSD on
    DC-removed IQ is used for SNR, bandwidth, peak frequency, and entropy.
    """
    raw = np.asarray(iq, dtype=np.complex64)
    i_vals = raw.real.astype(np.float64)
    q_vals = raw.imag.astype(np.float64)
    mag_sq = i_vals**2 + q_vals**2

    mean_power = float(np.mean(mag_sq))
    max_power = float(np.max(mag_sq))
    signal_power_db = 10.0 * np.log10(mean_power + _EPS)
    papr_db = 10.0 * np.log10((max_power + _EPS) / (mean_power + _EPS))

    freqs, psd_lin, _ = compute_welch_psd(raw, fs=fs, nperseg=nperseg)
    df = float(abs(freqs[1] - freqs[0])) if len(freqs) > 1 else fs

    # Peak frequency
    peak_idx = int(np.argmax(psd_lin))
    peak_freq_hz = float(freqs[peak_idx])

    # Noise floor (median PSD)
    noise_floor = float(np.median(psd_lin))
    above_mask = psd_lin > (noise_floor * 2.0)
    n_above = int(np.sum(above_mask))
    occ_ratio = n_above / float(len(psd_lin))

    if occ_ratio > 0.60:
        snr_confidence: Literal["high", "medium", "low"] = "low"
    elif occ_ratio > 0.35:
        snr_confidence = "medium"
    else:
        snr_confidence = "high"

    snr_db: float | None
    if n_above == 0 or noise_floor <= 0.0:
        snr_db = None
    else:
        sig_power_est = float(np.sum(psd_lin[above_mask])) * df - noise_floor * df * n_above
        noise_power_est = noise_floor * df * len(psd_lin)
        if sig_power_est <= 0.0 or noise_power_est <= 0.0:
            snr_db = None
        else:
            raw_snr = 10.0 * np.log10(sig_power_est / noise_power_est)
            snr_db = round(float(np.clip(raw_snr, -30.0, 60.0)), 3)

    # Occupied bandwidth (99% of excess power above noise floor, contiguous around peak)
    excess = np.maximum(psd_lin - noise_floor, 0.0)
    total_excess = float(np.sum(excess))
    if total_excess <= 0.0:
        bw_99 = 0.0
    else:
        target = 0.99 * total_excess
        left = peak_idx
        right = peak_idx
        accum = float(excess[peak_idx])
        while accum < target and (left > 0 or right < len(excess) - 1):
            left_val = float(excess[left - 1]) if left > 0 else -1.0
            right_val = float(excess[right + 1]) if right < len(excess) - 1 else -1.0
            if left_val >= right_val and left > 0:
                left -= 1
                accum += float(excess[left])
            elif right < len(excess) - 1:
                right += 1
                accum += float(excess[right])
            else:
                break
        bw_99 = float((right - left + 1) * df)

    # -3 dB bandwidth contiguous around peak
    half_peak = float(psd_lin[peak_idx]) * (10.0 ** (-3.0 / 10.0))
    l3 = peak_idx
    r3 = peak_idx
    while l3 > 0 and psd_lin[l3 - 1] >= half_peak:
        l3 -= 1
    while r3 < len(psd_lin) - 1 and psd_lin[r3 + 1] >= half_peak:
        r3 += 1
    bw_3db = float((r3 - l3 + 1) * df)

    # Spectral entropy normalized to [0, 1]
    psd_sum = float(np.sum(psd_lin))
    if psd_sum <= 0.0 or len(psd_lin) <= 1:
        spectral_entropy = 1.0
    else:
        p = psd_lin / psd_sum
        p_nz = p[p > 0]
        ent = -float(np.sum(p_nz * np.log2(p_nz))) / float(np.log2(len(psd_lin)))
        spectral_entropy = float(np.clip(ent, 0.0, 1.0))

    return SignalMetrics(
        snr_db=snr_db,
        snr_confidence=snr_confidence,
        peak_freq_hz=round(peak_freq_hz, 2),
        bandwidth_99_hz=round(bw_99, 2),
        bandwidth_3db_hz=round(bw_3db, 2),
        signal_power_db=round(signal_power_db, 3),
        mean_i=round(float(np.mean(i_vals)), 6),
        mean_q=round(float(np.mean(q_vals)), 6),
        var_i=round(float(np.var(i_vals)), 6),
        var_q=round(float(np.var(q_vals)), 6),
        spectral_entropy=round(spectral_entropy, 4),
        papr_db=round(papr_db, 3),
    )
