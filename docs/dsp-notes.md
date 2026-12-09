# DSP Formulas and Assumptions

This document records the exact Digital Signal Processing (DSP) definitions implemented in `backend/app/dsp/`.

## 1. Preprocessing (`preprocessing.py`)
- **DC Removal:** $x_{\text{dc}}[n] = x[n] - \frac{1}{N} \sum_{k=0}^{N-1} x[k]$
- **Unit Power Normalization (for ML & Constellation):**
  $$x_{\text{norm}}[n] = \frac{x_{\text{dc}}[n]}{\sqrt{\frac{1}{N} \sum_{k=0}^{N-1} |x_{\text{dc}}[k]|^2}}$$
- Raw (un-normalized) IQ is retained for absolute/relative power, mean, and variance metrics.

## 2. FFT Spectrum & Welch PSD (`fft.py`)
- **FFT Magnitude Spectrum:**
  Applies a periodic Hann window $w[n]$, computes `fftshift(fft(x * w))`, and normalizes by the window coherent gain $\sum w[n]$:
  $$M_{\text{dB}}[k] = 20 \log_{10}\left(\frac{|X[k]|}{\sum w[n]} + 10^{-12}\right)$$
  For captures longer than 65,536 samples, magnitude spectra are averaged across contiguous 65,536-sample blocks to keep response times under 2 s.
- **Welch PSD:**
  `scipy.signal.welch` with `nperseg = min(4096, N)`, `noverlap = nperseg // 2`, Hann window, `return_onesided=False`, `detrend=False`, `scaling="density"`, followed by `fftshift`. Output is in dB/Hz (relative units, not calibrated dBm/Hz).

## 3. Spectrogram (`spectrogram.py`)
- `scipy.signal.spectrogram` with Hann window, default `nperseg=256` (configurable `64..2048`), `overlap=0.5`, `return_onesided=False`, `fftshift` on the frequency axis.
- Output matrix is transposed to `[time_index][freq_index]` and average-pooled to at most `400 × 512` bins.

## 4. Signal Quality & Spectral Metrics (`metrics.py`)
- **Signal Power (dB):** $10 \log_{10}(\text{mean}(|x|^2) + 10^{-12})$.
- **PAPR (dB):** $10 \log_{10}(\max|x|^2 / \text{mean}(|x|^2))$.
- **Noise Floor:** Median of the linear Welch PSD.
  - *Caveat:* If a wideband signal occupies most of the capture bandwidth (> 60% of bins above `2 × noise_floor`), the median overestimates the noise floor and underestimates SNR; flagged with `snr_confidence = "low"`.
- **SNR Estimate (dB):**
  Bins above `2 × noise_floor` are treated as signal+noise:
  $$P_{\text{sig}} = \sum_{k \in \text{above}} P_{\text{PSD}}[k]\,\Delta f - N_{\text{above}} \cdot \text{noise\_floor} \cdot \Delta f$$
  $$P_{\text{noise}} = \text{noise\_floor} \cdot \Delta f \cdot N_{\text{bins}}$$
  $$\text{SNR}_{\text{dB}} = \text{clip}\left(10 \log_{10}\left(\frac{P_{\text{sig}}}{P_{\text{noise}}}\right), -30, 60\right)$$
  Returns `null` if no bins exceed threshold.
- **Occupied Bandwidth (99%):** Smallest contiguous frequency span around the peak bin containing 99% of excess PSD power above the noise floor.
- **−3 dB Bandwidth:** Contiguous frequency span around the peak bin where PSD remains within 3 dB of the peak.
- **Spectral Entropy:** Normalized Shannon entropy of the PSD treated as a probability distribution:
  $$H = \frac{-\sum_k p_k \log_2 p_k}{\log_2 K} \in [0, 1]$$
