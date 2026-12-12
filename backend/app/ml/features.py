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


def extract_features(iq: np.ndarray, fs: float = 1.0) -> np.ndarray:
    """
    Extract fixed-order ML feature vector (29 features) from a complex IQ signal.

    Operates on DC-removed, unit-power-normalized IQ so features are invariant to
    constant amplitude scaling. Adapts Welch PSD segment length for short windows
    (e.g. 128-sample RadioML windows use min(64, max(16, N // 2))).
    """
    x = preprocess_for_ml(iq).astype(np.complex128)
    welch_nperseg = min(64, max(16, len(x) // 2)) if len(x) < 1024 else None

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

    # 4. Spectral features (adaptive Welch nperseg for short windows)
    metrics = compute_signal_metrics(x.astype(np.complex64), fs=fs, nperseg=welch_nperseg)
    _, psd_lin, _ = compute_welch_psd(x, fs=fs, nperseg=welch_nperseg)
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


FEATURE_NAMES_V2: list[str] = FEATURE_NAMES + [
    # M-th power spectrum peaks (6)
    "pow2_peak_db",
    "pow2_peak_pos",
    "pow4_peak_db",
    "pow4_peak_pos",
    "pow8_peak_db",
    "pow8_peak_pos",
    # Sideband asymmetry (1)
    "sideband_asymmetry",
    # Envelope dynamics (5)
    "env_dip_frac",
    "env_ac_lag1",
    "env_ac_lag4",
    "env_ac_lag8",
    "env_subseg_cv",
    # Instantaneous frequency sub-segment stats (3)
    "f_inst_subseg_std_mean",
    "f_inst_subseg_mean_range",
    "f_inst_const_frac",
    # I/Q and higher-order moments/cumulants (7)
    "i_kurtosis",
    "q_kurtosis",
    "iq_corr",
    "rad_mom3",
    "rad_mom4",
    "cumulant_c60_abs",
    "cumulant_c63_abs",
]


def _mth_power_peak(x: np.ndarray, m: int) -> tuple[float, float]:
    spec = np.abs(np.fft.fftshift(np.fft.fft(x**m, n=512))) ** 2
    med = float(np.median(spec)) + _EPS
    pk_idx = int(np.argmax(spec))
    pk_db = 10.0 * np.log10(float(spec[pk_idx]) / med + _EPS)
    pk_pos = (pk_idx - 256) / 512.0
    return float(pk_db), float(pk_pos)


def _autocorr_lag(v: np.ndarray, lag: int) -> float:
    if len(v) <= lag:
        return 0.0
    vc = v - np.mean(v)
    denom = float(np.dot(vc, vc))
    if denom <= _EPS:
        return 0.0
    return float(np.dot(vc[:-lag], vc[lag:]) / denom)


def extract_features_v2(iq: np.ndarray, fs: float = 1.0) -> np.ndarray:
    """Extract 51-feature vector (original 29 + 22 P2 spectral/envelope/cumulant features)."""
    base = extract_features(iq, fs=fs)
    x = preprocess_for_ml(iq).astype(np.complex128)
    amp = np.abs(x)

    # 1. M-th power spectrum peaks (n=512 FFT of x^2, x^4, x^8)
    p2_db, p2_pos = _mth_power_peak(x, 2)
    p4_db, p4_pos = _mth_power_peak(x, 4)
    p8_db, p8_pos = _mth_power_peak(x, 8)

    # 2. Sideband asymmetry (upper vs lower half-spectrum power excluding DC)
    fft_pow = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
    mid = len(fft_pow) // 2
    lo_pow = float(np.sum(fft_pow[:mid]))
    hi_pow = float(np.sum(fft_pow[mid + 1 :]))
    sideband_asym = abs(hi_pow - lo_pow) / (hi_pow + lo_pow + _EPS)

    # 3. Envelope dynamics
    amp_mean = float(np.mean(amp)) + _EPS
    env_dip_frac = float(np.mean(amp < 0.30 * amp_mean))
    env_ac1 = _autocorr_lag(amp, 1)
    env_ac4 = _autocorr_lag(amp, 4)
    env_ac8 = _autocorr_lag(amp, 8)
    sub_amps = np.array_split(amp, 4)
    sub_means = np.array([float(np.mean(s)) for s in sub_amps if len(s) > 0])
    env_subseg_cv = float(np.std(sub_means) / amp_mean) if len(sub_means) > 1 else 0.0

    # 4. Instantaneous frequency sub-segment stats
    phi = np.unwrap(np.angle(x))
    f_inst = np.diff(phi) / (2.0 * np.pi)
    f_inst_c = f_inst - np.mean(f_inst)
    sub_f = np.array_split(f_inst_c, 4)
    f_sub_stds = [float(np.std(s)) for s in sub_f if len(s) > 0]
    f_sub_means = [float(np.mean(s)) for s in sub_f if len(s) > 0]
    f_subseg_std_mean = float(np.mean(f_sub_stds)) if f_sub_stds else 0.0
    f_subseg_mean_range = float(max(f_sub_means) - min(f_sub_means)) if f_sub_means else 0.0
    f_const_frac = (
        float(np.mean(np.abs(np.diff(f_inst_c)) < 0.005)) if len(f_inst_c) > 1 else 0.0
    )

    # 5. I/Q stats, radial moments, and 6th-order cumulants C60, C63
    i_val, q_val = x.real, x.imag
    i_kurt = float(stats.kurtosis(i_val, fisher=True)) if np.std(i_val) > _EPS else 0.0
    q_kurt = float(stats.kurtosis(q_val, fisher=True)) if np.std(q_val) > _EPS else 0.0
    iq_corr = (
        float(np.corrcoef(i_val, q_val)[0, 1])
        if (np.std(i_val) > _EPS and np.std(q_val) > _EPS)
        else 0.0
    )
    rad_mom3 = float(np.mean(amp**3))
    rad_mom4 = float(np.mean(amp**4))

    c20 = complex(np.mean(x**2))
    c21 = float(np.mean(amp**2))
    c41 = complex(np.mean((x**3) * np.conj(x)) - 3.0 * c20 * c21)
    c42 = float(np.mean(amp**4) - (abs(c20) ** 2) - 2.0 * (c21**2))
    c60 = complex(np.mean(x**6) - 15.0 * c20 * np.mean(x**4) + 30.0 * (c20**3))
    c63 = complex(
        np.mean((x**3) * (np.conj(x) ** 3))
        - 9.0 * c42 * c21
        - 6.0 * (c21**3)
        - 3.0 * c41 * np.conj(c20)
        - 3.0 * np.conj(c41) * c20
    )

    extra = np.array(
        [
            p2_db,
            p2_pos,
            p4_db,
            p4_pos,
            p8_db,
            p8_pos,
            sideband_asym,
            env_dip_frac,
            env_ac1,
            env_ac4,
            env_ac8,
            env_subseg_cv,
            f_subseg_std_mean,
            f_subseg_mean_range,
            f_const_frac,
            i_kurt,
            q_kurt,
            iq_corr,
            rad_mom3,
            rad_mom4,
            abs(c60),
            abs(c63),
        ],
        dtype=np.float64,
    )
    vec = np.concatenate([base, extra])
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec
