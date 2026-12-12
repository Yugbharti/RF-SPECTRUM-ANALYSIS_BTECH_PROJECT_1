from typing import Literal

import numpy as np
from scipy import signal


def butterworth_filter(
    iq: np.ndarray,
    fs: float,
    btype: Literal["lowpass", "highpass", "bandpass"],
    cutoff_hz: float | tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth filter (SOS + sosfiltfilt) to a complex IQ signal.

    Note: Because `butter` operates on real-valued frequency responses, this filters
    I and Q symmetrically around DC (0 Hz baseband).
    """
    nyquist = 0.5 * fs
    if isinstance(cutoff_hz, tuple):
        lo = float(np.clip(cutoff_hz[0] / nyquist, 1e-4, 0.998))
        hi = float(np.clip(cutoff_hz[1] / nyquist, lo + 1e-4, 0.999))
        wn: float | list[float] = [lo, hi]
    else:
        wn = float(np.clip(cutoff_hz / nyquist, 1e-4, 0.999))

    sos = signal.butter(order, wn, btype=btype, output="sos")
    i_filt = signal.sosfiltfilt(sos, iq.real.astype(np.float64))
    q_filt = signal.sosfiltfilt(sos, iq.imag.astype(np.float64))
    return (i_filt + 1j * q_filt).astype(np.complex64)


def notch_filter(
    iq: np.ndarray,
    fs: float,
    notch_freq_hz: float,
    quality_factor: float = 20.0,
) -> np.ndarray:
    """Apply a zero-phase IIR notch filter to suppress narrowband interference."""
    nyquist = 0.5 * fs
    w0 = float(np.clip(abs(notch_freq_hz) / nyquist, 1e-4, 0.999))
    b, a = signal.iirnotch(w0, max(1.0, float(quality_factor)))
    i_filt = signal.filtfilt(b, a, iq.real.astype(np.float64))
    q_filt = signal.filtfilt(b, a, iq.imag.astype(np.float64))
    return (i_filt + 1j * q_filt).astype(np.complex64)


def apply_optional_filter(
    iq: np.ndarray,
    fs: float,
    filter_type: Literal["none", "lowpass", "highpass", "bandpass", "notch"] = "none",
    cutoff_low_hz: float | None = None,
    cutoff_high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Apply an optional baseband filter if filter_type != 'none'."""
    if filter_type == "none":
        return iq
    nyquist = 0.5 * fs
    if filter_type == "lowpass":
        hi = cutoff_high_hz if cutoff_high_hz is not None else 0.25 * fs
        return butterworth_filter(iq, fs, "lowpass", min(abs(hi), 0.98 * nyquist), order=order)
    if filter_type == "highpass":
        lo = cutoff_low_hz if cutoff_low_hz is not None else 0.05 * fs
        return butterworth_filter(iq, fs, "highpass", max(abs(lo), 1e-3 * nyquist), order=order)
    if filter_type == "bandpass":
        lo = abs(cutoff_low_hz) if cutoff_low_hz is not None else 0.05 * fs
        hi = abs(cutoff_high_hz) if cutoff_high_hz is not None else 0.30 * fs
        if lo >= hi:
            hi = min(0.98 * nyquist, lo + 0.05 * fs)
        return butterworth_filter(iq, fs, "bandpass", (lo, hi), order=order)
    if filter_type == "notch":
        center = abs(cutoff_low_hz) if cutoff_low_hz is not None else 0.1 * fs
        return notch_filter(iq, fs, center, quality_factor=max(5.0, float(order) * 5.0))
    return iq
