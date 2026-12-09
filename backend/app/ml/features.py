import logging

import numpy as np
from scipy import signal, stats

from app.dsp.fft import compute_welch_psd
from app.dsp.metrics import compute_signal_metrics
from app.dsp.preprocessing import preprocess_for_ml

logger = logging.getLogger(__name__)

_EPS = 1e-12

FEATURE_NAMES: list[str] = [
    # Instantaneous amplitude (6)
    "amp_mean",
    "amp_std",
    "amp_skew",
    "amp_kurtosis",
    "amp_std_over_mean",
    "amp_max_over_mean",
    # Instantaneous frequency (3)
    "f_inst_std",
    "f_inst_kurtosis",
    "f_inst_max_abs",
    # Higher-order cumulant magnitudes (4)
    "cumulant_c20_abs",
    "cumulant_c40_abs",
    "cumulant_c41_abs",
    "cumulant_c42_abs",
    # Spectral features (6)
    "spectral_entropy",
    "norm_bw_99",
    "spectral_flatness",
    "spectral_kurtosis",
    "psd_peak_to_median_db",
    "num_psd_peaks_10db",
    # Quality features (2)
    "papr_db",
    "estimated_snr_db",
    # Constellation radius histogram (8)
    "rad_hist_0",
    "rad_hist_1",
    "rad_hist_2",
    "rad_hist_3",
    "rad_hist_4",
    "rad_hist_5",
    "rad_hist_6",
    "rad_hist_7",
]


def extract_features(iq: np.ndarray, fs: float) -> np.ndarray:
    """
    Extract fixed-order ML feature vector (29 features) from a complex IQ signal.

    Operates on DC-removed, unit-power-normalized IQ so features are invariant to
    constant amplitude scaling.
    """
    x = preprocess_for_ml(iq).astype(np.complex128)

    # 1. Instantaneous amplitude
    amp = np.abs(x)
    amp_mean = float(np.mean(amp))
    amp_std = float(np.std(amp))
    amp_skew = float(stats.skew(amp)) if amp_std > _EPS else 0.0
    amp_kurt = float(stats.kurtosis(amp, fisher=True)) if amp_std > _EPS else 0.0
    amp_std_over_mean = amp_std / (amp_mean + _EPS)
    amp_max_over_mean = float(np.max(amp)) / (amp_mean + _EPS)

    # 2. Instantaneous frequency (normalized by fs -> cycles/sample)
    phi = np.unwrap(np.angle(x))
    f_inst = np.diff(phi) / (2.0 * np.pi)
    f_inst_centered = f_inst - np.mean(f_inst)
    f_inst_std = float(np.std(f_inst_centered))
    f_inst_kurt = float(stats.kurtosis(f_inst_centered, fisher=True)) if f_inst_std > _EPS else 0.0
    f_inst_max_abs = float(np.max(np.abs(f_inst_centered))) if len(f_inst_centered) > 0 else 0.0

    # 3. Higher-order cumulants (x is zero-mean, unit power)
    c20 = complex(np.mean(x**2))
    c21 = float(np.mean(amp**2))
    c40 = complex(np.mean(x**4) - 3.0 * (c20**2))
    c41 = complex(np.mean((x**3) * np.conj(x)) - 3.0 * c20 * c21)
    c42 = float(np.mean(amp**4) - (abs(c20) ** 2) - 2.0 * (c21**2))

    # 4. Spectral features
    metrics = compute_signal_metrics(x.astype(np.complex64), fs=fs)
    _, psd_lin, _ = compute_welch_psd(x, fs=fs)
    psd_pos = np.maximum(psd_lin, _EPS)
    psd_mean = float(np.mean(psd_pos))
    psd_gmean = float(stats.gmean(psd_pos))
    spectral_flatness = psd_gmean / (psd_mean + _EPS)
    spectral_kurtosis = float(stats.kurtosis(psd_pos, fisher=True))
    psd_median = float(np.median(psd_pos))
    psd_peak_to_median_db = 10.0 * np.log10(float(np.max(psd_pos)) / (psd_median + _EPS))

    peaks, _ = signal.find_peaks(psd_pos, height=psd_median * 10.0)
    num_psd_peaks_10db = float(len(peaks))
    norm_bw_99 = metrics.bandwidth_99_hz / float(fs)

    # 5. Quality
    snr_val = metrics.snr_db if metrics.snr_db is not None else -30.0

    # 6. Constellation radius histogram (8 bins in [0, 2.5])
    hist, _ = np.histogram(amp, bins=8, range=(0.0, 2.5))
    hist_norm = hist.astype(np.float64) / float(max(1, len(amp)))

    vec = np.array(
        [
            amp_mean,
            amp_std,
            amp_skew,
            amp_kurt,
            amp_std_over_mean,
            amp_max_over_mean,
            f_inst_std,
            f_inst_kurt,
            f_inst_max_abs,
            abs(c20),
            abs(c40),
            abs(c41),
            abs(c42),
            metrics.spectral_entropy,
            norm_bw_99,
            spectral_flatness,
            spectral_kurtosis,
            psd_peak_to_median_db,
            num_psd_peaks_10db,
            metrics.papr_db,
            snr_val,
            *hist_norm.tolist(),
        ],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(vec)):
        logger.warning("Non-finite values detected in extracted features; replacing with 0.0")
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    return vec
