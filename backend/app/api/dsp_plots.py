from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_id
from app.database.session import get_db
from app.dsp.fft import (
    compute_fft_spectrum,
    compute_welch_psd,
    decimate_waveform,
    downsample_spectrum,
)
from app.dsp.filtering import apply_optional_filter
from app.dsp.metrics import compute_signal_metrics
from app.dsp.preprocessing import preprocess_for_ml
from app.dsp.spectrogram import compute_spectrogram
from app.models.schemas import (
    ConstellationResponse,
    SignalMetrics,
    SpectrogramResponse,
    SpectrumResponse,
    WaveformResponse,
)
from app.services import signal_store

router = APIRouter(prefix="/signals", tags=["dsp"])


@router.get(
    "/{signal_id}/waveform", response_model=WaveformResponse, summary="Get decimated IQ waveform"
)
def get_waveform(
    signal_id: str,
    start_s: float | None = Query(default=None, ge=0),
    end_s: float | None = Query(default=None, ge=0),
    filter_type: Literal["none", "lowpass", "highpass", "bandpass", "notch"] = Query(
        default="none"
    ),
    cutoff_low_hz: float | None = Query(default=None, ge=0),
    cutoff_high_hz: float | None = Query(default=None, ge=0),
    filter_order: int = Query(default=4, ge=1, le=8),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> WaveformResponse:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    iq = apply_optional_filter(
        iq,
        fs=float(rec.sample_rate_hz),
        filter_type=filter_type,
        cutoff_low_hz=cutoff_low_hz,
        cutoff_high_hz=cutoff_high_hz,
        order=filter_order,
    )
    t, i_vals, q_vals, mag = decimate_waveform(
        iq=iq,
        fs=rec.sample_rate_hz,
        start_s=start_s,
        end_s=end_s,
        max_points=5000,
    )
    return WaveformResponse(time_s=t, i=i_vals, q=q_vals, magnitude=mag)


@router.get(
    "/{signal_id}/spectrum",
    response_model=SpectrumResponse,
    summary="Get FFT magnitude and Welch PSD",
)
def get_spectrum(
    signal_id: str,
    f_min: float | None = Query(default=None),
    f_max: float | None = Query(default=None),
    filter_type: Literal["none", "lowpass", "highpass", "bandpass", "notch"] = Query(
        default="none"
    ),
    cutoff_low_hz: float | None = Query(default=None, ge=0),
    cutoff_high_hz: float | None = Query(default=None, ge=0),
    filter_order: int = Query(default=4, ge=1, le=8),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SpectrumResponse:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    fs = rec.sample_rate_hz
    iq = apply_optional_filter(
        iq,
        fs=float(fs),
        filter_type=filter_type,
        cutoff_low_hz=cutoff_low_hz,
        cutoff_high_hz=cutoff_high_hz,
        order=filter_order,
    )

    freqs_fft, mag_db = compute_fft_spectrum(iq, fs=fs)
    freqs_psd, _, psd_db = compute_welch_psd(iq, fs=fs)
    # Interpolate FFT magnitude onto PSD frequency grid so axes align cleanly
    mag_on_psd = np.interp(freqs_psd, freqs_fft, mag_db)

    absolute = rec.center_freq_hz is not None
    shift = float(rec.center_freq_hz) if rec.center_freq_hz is not None else 0.0
    freqs_out = freqs_psd + shift

    if f_min is not None or f_max is not None:
        lo = f_min if f_min is not None else float(freqs_out[0])
        hi = f_max if f_max is not None else float(freqs_out[-1])
        mask = (freqs_out >= lo) & (freqs_out <= hi)
        if np.any(mask):
            freqs_out = freqs_out[mask]
            mag_on_psd = mag_on_psd[mask]
            psd_db = psd_db[mask]

    f_list, m_list, p_list = downsample_spectrum(freqs_out, mag_on_psd, psd_db, max_points=2048)
    return SpectrumResponse(freq_hz=f_list, magnitude_db=m_list, psd_db=p_list, absolute=absolute)


@router.get(
    "/{signal_id}/spectrogram",
    response_model=SpectrogramResponse,
    summary="Get bounded spectrogram",
)
def get_spectrogram(
    signal_id: str,
    nperseg: int = Query(default=256, ge=64, le=2048),
    overlap: float = Query(default=0.5, ge=0.0, le=0.9),
    filter_type: Literal["none", "lowpass", "highpass", "bandpass", "notch"] = Query(
        default="none"
    ),
    cutoff_low_hz: float | None = Query(default=None, ge=0),
    cutoff_high_hz: float | None = Query(default=None, ge=0),
    filter_order: int = Query(default=4, ge=1, le=8),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SpectrogramResponse:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    iq = apply_optional_filter(
        iq,
        fs=float(rec.sample_rate_hz),
        filter_type=filter_type,
        cutoff_low_hz=cutoff_low_hz,
        cutoff_high_hz=cutoff_high_hz,
        order=filter_order,
    )
    times, freqs, power_db = compute_spectrogram(
        iq=iq,
        fs=rec.sample_rate_hz,
        nperseg=nperseg,
        overlap=overlap,
    )
    if rec.center_freq_hz is not None:
        freqs = [round(f + float(rec.center_freq_hz), 2) for f in freqs]
    return SpectrogramResponse(time_s=times, freq_hz=freqs, power_db=power_db)


@router.get(
    "/{signal_id}/constellation",
    response_model=ConstellationResponse,
    summary="Get normalized IQ constellation points",
)
def get_constellation(
    signal_id: str,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> ConstellationResponse:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    norm_iq = preprocess_for_ml(iq)
    if len(norm_iq) > 4000:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(norm_iq), size=4000, replace=False))
        norm_iq = norm_iq[idx]
    return ConstellationResponse(
        i=[round(float(v), 5) for v in norm_iq.real],
        q=[round(float(v), 5) for v in norm_iq.imag],
    )


@router.get(
    "/{signal_id}/filtered-metrics",
    response_model=SignalMetrics,
    summary="Compute DSP metrics after optional baseband filtering",
)
def get_filtered_metrics(
    signal_id: str,
    filter_type: Literal["none", "lowpass", "highpass", "bandpass", "notch"] = Query(
        default="none"
    ),
    cutoff_low_hz: float | None = Query(default=None, ge=0),
    cutoff_high_hz: float | None = Query(default=None, ge=0),
    filter_order: int = Query(default=4, ge=1, le=8),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> SignalMetrics:
    rec = signal_store.get_signal_record(db, signal_id, user_id=user_id)
    iq = signal_store.load_signal_iq(rec)
    fs = float(rec.sample_rate_hz)
    filtered = apply_optional_filter(
        iq,
        fs=fs,
        filter_type=filter_type,
        cutoff_low_hz=cutoff_low_hz,
        cutoff_high_hz=cutoff_high_hz,
        order=filter_order,
    )
    return compute_signal_metrics(filtered, fs=fs)
