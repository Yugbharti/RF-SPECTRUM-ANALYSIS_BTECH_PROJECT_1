import numpy as np
from scipy import fft, signal

from app.dsp.preprocessing import get_window, remove_dc

_EPS = 1e-12


def compute_fft_spectrum(
    iq: np.ndarray,
    fs: float,
    max_fft_len: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Hann-windowed, fftshifted magnitude spectrum in dB.

    For very long signals (> max_fft_len), computes an averaged segment FFT
    to keep latency well under 2s while preserving frequency resolution.
    """
    x = remove_dc(iq).astype(np.complex128)
    n = len(x)
    if n <= max_fft_len:
        w = get_window("hann", n)
        w_sum = float(np.sum(w))
        spec = fft.fftshift(fft.fft(x * w))
        mag_db = 20.0 * np.log10(np.abs(spec) / (w_sum + _EPS) + _EPS)
        freqs = fft.fftshift(fft.fftfreq(n, d=1.0 / fs))
        return freqs, mag_db

    # Segment-averaged magnitude spectrum for > max_fft_len signals
    seg_len = max_fft_len
    n_segs = n // seg_len
    w = get_window("hann", seg_len)
    w_sum = float(np.sum(w))
    acc = np.zeros(seg_len, dtype=np.float64)
    for idx in range(n_segs):
        seg = x[idx * seg_len : (idx + 1) * seg_len]
        spec = fft.fftshift(fft.fft(seg * w))
        acc += np.abs(spec) / (w_sum + _EPS)
    acc /= float(n_segs)
    mag_db = 20.0 * np.log10(acc + _EPS)
    freqs = fft.fftshift(fft.fftfreq(seg_len, d=1.0 / fs))
    return freqs, mag_db


def compute_welch_psd(
    iq: np.ndarray,
    fs: float,
    nperseg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute two-sided fftshifted Welch PSD.

    Returns (freqs_hz, psd_linear, psd_db_per_hz).
    """
    x = remove_dc(iq).astype(np.complex128)
    n = len(x)
    seg = min(nperseg or 4096, n)
    noverlap = seg // 2
    freqs, psd = signal.welch(
        x,
        fs=fs,
        nperseg=seg,
        noverlap=noverlap,
        window="hann",
        return_onesided=False,
        detrend=False,
        scaling="density",
    )
    freqs_shifted = fft.fftshift(freqs)
    psd_shifted = fft.fftshift(np.real(psd))
    psd_shifted = np.maximum(psd_shifted, 0.0)
    psd_db = 10.0 * np.log10(psd_shifted + _EPS)
    return freqs_shifted, psd_shifted, psd_db


def downsample_spectrum(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    psd_db: np.ndarray,
    max_points: int = 2048,
) -> tuple[list[float], list[float], list[float]]:
    """Downsample spectrum arrays to <= max_points using peak-preserving max-pooling."""
    if len(freqs) != len(psd_db):
        # Interpolate mag_db onto freqs if lengths differ
        mag_db = np.interp(freqs, np.linspace(freqs[0], freqs[-1], len(mag_db)), mag_db)

    n = len(freqs)
    if n <= max_points:
        return (
            [round(float(v), 4) for v in freqs],
            [round(float(v), 4) for v in mag_db],
            [round(float(v), 4) for v in psd_db],
        )

    edges = np.linspace(0, n, max_points + 1, dtype=int)
    out_f: list[float] = []
    out_m: list[float] = []
    out_p: list[float] = []
    for k in range(max_points):
        s, e = int(edges[k]), int(edges[k + 1])
        if e <= s:
            continue
        out_f.append(round(float(np.mean(freqs[s:e])), 4))
        out_m.append(round(float(np.max(mag_db[s:e])), 4))
        out_p.append(round(float(np.max(psd_db[s:e])), 4))
    return out_f, out_m, out_p


def decimate_waveform(
    iq: np.ndarray,
    fs: float,
    start_s: float | None = None,
    end_s: float | None = None,
    max_points: int = 5000,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Decimate IQ waveform to <= max_points using min/max-preserving buckets."""
    n_total = len(iq)
    start_idx = max(0, int(round((start_s or 0.0) * fs)))
    end_idx = min(n_total, int(round((end_s if end_s is not None else n_total / fs) * fs)))
    if end_idx <= start_idx:
        end_idx = min(n_total, start_idx + 1)

    seg = iq[start_idx:end_idx]
    t = (np.arange(start_idx, end_idx, dtype=np.float64)) / fs
    i_arr = seg.real.astype(np.float64)
    q_arr = seg.imag.astype(np.float64)
    mag_arr = np.abs(seg).astype(np.float64)

    n = len(seg)
    if n <= max_points:
        return (
            [round(float(v), 7) for v in t],
            [round(float(v), 5) for v in i_arr],
            [round(float(v), 5) for v in q_arr],
            [round(float(v), 5) for v in mag_arr],
        )

    buckets = max_points // 2
    edges = np.linspace(0, n, buckets + 1, dtype=int)
    out_t: list[float] = []
    out_i: list[float] = []
    out_q: list[float] = []
    out_m: list[float] = []

    for k in range(buckets):
        s, e = int(edges[k]), int(edges[k + 1])
        if e <= s:
            continue
        sub_m = mag_arr[s:e]
        idx_min = s + int(np.argmin(sub_m))
        idx_max = s + int(np.argmax(sub_m))
        first, second = (idx_min, idx_max) if idx_min <= idx_max else (idx_max, idx_min)
        for idx in (first, second):
            out_t.append(round(float(t[idx]), 7))
            out_i.append(round(float(i_arr[idx]), 5))
            out_q.append(round(float(q_arr[idx]), 5))
            out_m.append(round(float(mag_arr[idx]), 5))

    return out_t, out_i, out_q, out_m
