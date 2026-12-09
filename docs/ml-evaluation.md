# ML Model Evaluation

Generated: `2026-12-09T11:06:48.234637+00:00`  
Dataset size: **10500** synthetic recordings (70% train / 15% val / 15% test, grouped by `recording_id`).

> **Caveat:** Models are trained and evaluated on synthetic IQ signals. Real-world RF captures with multipath fading, hardware impairments, and unmodeled interference will perform worse.

## 1. Model Comparison (Held-out Test Split)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Random Forest | 0.7917 | 0.7922 | 0.7922 |
| SVM (RBF) | 0.7905 | 0.7898 | 0.7898 |

## 2. Per-Class Metrics (Random Forest)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| AM | 1.0000 | 1.0000 | 1.0000 | 225 |
| FM | 0.8899 | 0.8622 | 0.8758 | 225 |
| BPSK | 0.7321 | 0.6800 | 0.7051 | 225 |
| QPSK | 0.6376 | 0.6489 | 0.6432 | 225 |
| 8PSK | 0.5947 | 0.6000 | 0.5973 | 225 |
| 16QAM | 0.6983 | 0.7511 | 0.7238 | 225 |
| Noise | 1.0000 | 1.0000 | 1.0000 | 225 |

## 3. Accuracy vs SNR (Fresh Unseen Test Recordings)

| SNR (dB) | Random Forest | SVM (RBF) |
|---|---|---|
| -10 | 0.3812 | 0.2938 |
| -5 | 0.4604 | 0.4062 |
| 0 | 0.5792 | 0.5500 |
| 5 | 0.7979 | 0.7937 |
| 10 | 0.9479 | 0.9667 |
| 20 | 0.9917 | 0.9979 |

## 4. Anomaly Detection (Isolation Forest)

- Held-out normal test signals (SNR >= -5 dB or Noise): **1348**
- False-positive rate (normal signals): **0.0215**
- Detection rate (`cw_spur`, n=90): **0.8778**
- Detection rate (`burst`, n=90): **1.0000**
- Detection rate (`wideband_jammer`, n=90): **0.0000**

> **Honest note on `wideband_jammer`:** Because feature extraction normalizes each signal to unit average power and `Noise` (complex white Gaussian noise) is an in-distribution training class, a strong wideband Gaussian jammer looks statistically indistinguishable from normal `Noise` in normalized feature space. Catching wideband jammers requires comparing un-normalized power against a calibrated baseline.
