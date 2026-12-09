# Limitations & Scope

1. **Not a live RF scanner:** No SDR hardware input is used; the platform analyzes pre-recorded (`.npy`, `.npz`, `.csv`, `.complex64`) or synthetically generated IQ captures only.
2. **Not a drone-detection or threat-identification system:** Modulation classification (e.g., QPSK, FM) does not identify specific devices, emitters, or intent.
3. **Synthetic training distribution:** Classifiers and the anomaly detector are trained on synthetic baseband IQ signals (`-10` to `20` dB SNR). Real-world RF recordings with multipath fading, hardware impairments, and unmodeled interference will perform worse. Reported accuracy metrics apply only to the described synthetic test conditions.
4. **Relative measurements:** Frequencies are baseband offsets (`-fs/2` to `+fs/2`) unless a center frequency is provided. Power and SNR are uncalibrated relative estimates.
5. **Wideband SNR bias:** The median-PSD noise-floor estimator can overestimate the noise floor and underestimate SNR when a wideband signal occupies most of the capture bandwidth (flagged with `snr_confidence: "low"`).
6. **Anomaly definition:** An anomaly flag means the signal's normalized feature vector looks statistically unusual compared with the synthetic training distribution (e.g., CW spurs or transient bursts). It does **not** indicate malicious activity, and wideband Gaussian jammers are indistinguishable from the in-distribution `Noise` class after unit-power normalization.
