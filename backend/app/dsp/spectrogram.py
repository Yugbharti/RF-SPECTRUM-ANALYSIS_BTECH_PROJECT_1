import numpy as np
from scipy import fft, signal

from app.dsp.preprocessing import remove_dc

_EPS = 1e-12


def compute_spectrogram(
    iq: np.ndarray,
    fs: float,
    nperseg: int = 256,
    overlap: float = 0.5,
    max_time_bins: int = 400,
    max_freq_bins: int = 512,
) -> tuple[list[float], list[float], list[list[float]]]:
    """
    Compute fftshifted spectrogram in dB, bounded to <= max_time_bins x max_freq_bins.

    Returns (time_s, freq_hz, power_db[time_idx][freq_idx]).
    """
    x = remove_dc(iq).astype(np.complex128)
    seg = max(32, min(int(nperseg), 2048, len(x) // 2 if len(x) < 256 else len(x)))
    noverlap = int(round(seg * min(max(overlap, 0.0), 0.9)))
    if noverlap >= seg:
        noverlap = seg - 1

    freqs, times, sxx = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=seg,
        noverlap=noverlap,
        return_onesided=False,
        detrend=False,
        scaling="density",
        mode="psd",
    )

    freqs_shifted = fft.fftshift(freqs)
    sxx_shifted = fft.fftshift(np.real(sxx), axes=0)
    # Transpose to [time][freq]
    power_tf = np.maximum(sxx_shifted.T, 0.0)

    n_t, n_f = power_tf.shape
    if n_t > max_time_bins:
        t_edges = np.linspace(0, n_t, max_time_bins + 1, dtype=int)
        pooled_t = np.zeros((max_time_bins, n_f), dtype=np.float64)
        new_times = np.zeros(max_time_bins, dtype=np.float64)
        for k in range(max_time_bins):
            s, e = int(t_edges[k]), int(t_edges[k + 1])
            pooled_t[k] = np.mean(power_tf[s:e], axis=0)
            new_times[k] = float(np.mean(times[s:e]))
        power_tf = pooled_t
        times = new_times

    n_t, n_f = power_tf.shape
    if n_f > max_freq_bins:
        f_edges = np.linspace(0, n_f, max_freq_bins + 1, dtype=int)
        pooled_f = np.zeros((n_t, max_freq_bins), dtype=np.float64)
        new_freqs = np.zeros(max_freq_bins, dtype=np.float64)
        for k in range(max_freq_bins):
            s, e = int(f_edges[k]), int(f_edges[k + 1])
            pooled_f[:, k] = np.mean(power_tf[:, s:e], axis=1)
            new_freqs[k] = float(np.mean(freqs_shifted[s:e]))
        power_tf = pooled_f
        freqs_shifted = new_freqs

    power_db = 10.0 * np.log10(power_tf + _EPS)
    return (
        [round(float(v), 6) for v in times],
        [round(float(v), 2) for v in freqs_shifted],
        [[round(float(val), 2) for val in row] for row in power_db],
    )
