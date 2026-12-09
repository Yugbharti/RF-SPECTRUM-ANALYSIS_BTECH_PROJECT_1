import numpy as np
from scipy import signal


def remove_dc(iq: np.ndarray) -> np.ndarray:
    """Remove DC offset from a complex IQ array."""
    arr = np.asarray(iq, dtype=np.complex64)
    return (arr - np.mean(arr)).astype(np.complex64)


def normalize_power(iq: np.ndarray) -> np.ndarray:
    """Normalize complex IQ array to unit average power (mean(|x|^2) == 1)."""
    arr = np.asarray(iq, dtype=np.complex64)
    power = float(np.mean(np.abs(arr) ** 2))
    if power <= 0.0 or not np.isfinite(power):
        return np.zeros_like(arr, dtype=np.complex64)
    return (arr / np.sqrt(power)).astype(np.complex64)


def preprocess_for_ml(iq: np.ndarray) -> np.ndarray:
    """Remove DC offset and normalize to unit average power for ML feature extraction."""
    return normalize_power(remove_dc(iq))


def get_window(name: str, length: int) -> np.ndarray:
    """Return a real-valued window of the specified length."""
    return signal.get_window(name, length, fftbins=True).astype(np.float64)
