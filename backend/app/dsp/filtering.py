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
        wn: float | list[float] = [cutoff_hz[0] / nyquist, cutoff_hz[1] / nyquist]
    else:
        wn = cutoff_hz / nyquist

    sos = signal.butter(order, wn, btype=btype, output="sos")
    i_filt = signal.sosfiltfilt(sos, iq.real.astype(np.float64))
    q_filt = signal.sosfiltfilt(sos, iq.imag.astype(np.float64))
    return (i_filt + 1j * q_filt).astype(np.complex64)
