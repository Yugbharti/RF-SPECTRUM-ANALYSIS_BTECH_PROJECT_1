# RF Spectrum Intelligence Platform

> **B.Tech Project 1** — Supervised by **Dr. Sanjay Patidar**  
> **Team:** Yug (`23/SE/181`) · Rohit Kumar (`23/SE/129`)

A full-stack radio frequency (IQ) signal analysis, automatic modulation classification, and statistical anomaly detection workbench built with **Next.js 16**, **FastAPI**, **SciPy/NumPy**, **scikit-learn**, **PyTorch (1D-CNN)**, and **Neon** (Lakebase Postgres, Object Storage, and Managed Auth with Google OAuth).

---

## Showcase

### Landing Page & Interactive Demo Workbench
![Landing Page](docs/screenshots/landing-page.jpg)

### Live Signal Analyzer (Spectrum, Welch PSD & Inferno Waterfall)
![Signal Analyzer Workbench](docs/screenshots/analyzer-workbench.jpg)

---

## Key Features

- **Multi-Format IQ Ingestion & Validation:** Upload `.npy`, `.npz`, `.csv` (`I,Q`), and `.complex64` (interleaved float32) captures up to 100 MB, load 10 built-in samples, or synthesize deterministic test signals across 7 classes (`AM`, `FM`, `BPSK`, `QPSK`, `8PSK`, `16QAM`, `Noise`) with optional anomaly injections (`cw_spur`, `burst`, `wideband_jammer`).
- **Real-Time DSP Engine & Advanced Filtering UI (`< 1.5 s` for 1M samples):**
  - Hann-windowed FFT magnitude spectrum and two-sided Welch PSD (`fftshift` preserved).
  - Percentile-scaled **Inferno Spectrogram / Waterfall** (up to `400 × 512` bins, configurable FFT size).
  - Interactive **Advanced DSP Filter** controls on `/analyzer/[id]` (zero-phase Butterworth `lowpass`, `highpass`, `bandpass`, and IIR `notch`) with live `/filtered-metrics` recalculation.
  - Min/max-preserving waveform decimation and power-normalized IQ constellation plots with Plotly.js PNG export.
  - Quality metrics: estimated SNR (with confidence level), peak frequency offset, 99% occupied bandwidth, `-3 dB` bandwidth, relative signal power, mean/variance, spectral entropy, and PAPR.
- **ML Modulation Classification (`51-Feature HistGB`, `1D-CNN` & `Hybrid Fusion`):**
  - 51 scale-invariant amplitude, instantaneous frequency, higher-order cumulant (`|C20|`–`|C63|`), spectral, and constellation features (`FEATURE_NAMES_V2`), plus raw `(2, 128)` IQ processing via PyTorch `AMC1DCNN`.
  - **Hybrid Fusion (`0.60 * 1D-CNN + 0.40 * Hybrid HistGB`)**, standalone **1D-CNN**, **Hybrid HistGB**, **HistGB**, **Random Forest**, and **RBF SVM**, with modulation-family grouping and confidence-calibrated selective abstention (`tau = 0.60`).
  - Calibrated `radioml_like` synthetic IQ generator (`generators_radioml.py`) bridging synthetic-to-real domain shift, plus a dedicated Model Evaluation page with confusion matrix heatmap and **Accuracy-vs-SNR** curves.
- **Statistical Anomaly Detection:**
  - **Isolation Forest** trained on in-distribution signals (`SNR >= -5 dB` and `Noise`), returning normalized `[0, 1]` scores, threshold comparison, and top-5 heuristic z-score feature attributions.
- **Multi-Signal Analysis, PDF Reports & Feature-Flagged Ollama:**
  - **Multi-Signal Workspace (`/multi-signal`, `POST /api/multi-analyze`):** Analyze 2–6 captures simultaneously with overlaid Welch PSD spectra and a comparative telemetry matrix.
  - **Per-Signal PDF, Markdown & JSON Export:** Download formatted single-signal PDF intelligence reports (`GET /api/signals/{id}/report?format=pdf`) directly from `/reports/[id]`.
  - **Feature-Flagged Ollama Reports:** Set `USE_OLLAMA_REPORTS=true` in `.env` to generate summaries via local Ollama (`/api/generate`) with automatic fallback to deterministic templates when offline.
  - Filterable analysis history, **side-by-side 2-signal comparison**, and **CSV / JSON** exports.
- **Neon Persistence & Multi-User Isolation:**
  - **Neon Postgres** + **Alembic** migrations (`0001_initial_schema`, `0002_add_user_id`), immutable analyses with `model_runs` provenance, soft-delete and explicit purge.
  - **Neon Object Storage** (S3-compatible private `uploads` bucket) with SHA-256 content-addressed deduplication.
  - **Neon Auth** (email/password + **Google OAuth**) with per-user signal and history isolation.

---

## Architecture

```mermaid
flowchart LR
    User["Browser (Next.js 16 + Plotly.js :3000)"] -->|Auth Cookie| Auth["Neon Managed Auth + Google OAuth"]
    User -->|/api/backend proxy + X-User-Id| API["FastAPI (:8000)"]
    API --> DSP["DSP Engine (FFT, Welch PSD, Spectrogram, Metrics)"]
    API --> ML["scikit-learn (RF, SVM, Isolation Forest)"]
    API --> DB["Neon Lakebase Postgres (SQLAlchemy + Alembic)"]
    API --> S3["Neon Object Storage (SHA-256 IQ Captures)"]
```

---

## Quick Start

### 1. Configure Environment & Neon
```bash
cp .env.example .env
# Fill in DATABASE_URL, TEST_DATABASE_URL, NEON_AUTH_*, AWS_* (or run `neon init` + `neon deploy`)
```

### 2. Backend Setup & Migrations
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
python -m app.dsp.make_samples
python -m app.ml.train
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup
```bash
cd frontend
npm install
cp .env.example .env.local
# Add NEON_AUTH_BASE_URL and NEON_AUTH_COOKIE_SECRET to frontend/.env.local
npm run dev
```

Open **http://localhost:3000** in your browser.

---

## ML Evaluation Summary (DeepSig RadioML 2016.10A)

Trained and evaluated on **DeepSig RadioML 2016.10A** (`220,000` `128`-sample IQ windows, `11` classes, `20` SNRs from `-20` to `+18` dB; stratified `70% / 15% / 15%` split by `(label, snr)`). See [docs/ml-evaluation.md](docs/ml-evaluation.md) for full tables, ablations, and cross-dataset results.

| Model / Detector | Metric | Value | Notes |
|---|---|---|---|
| **Hybrid Fusion** (`0.60 * 1D-CNN + 0.40 * Hybrid HistGB`) | All-SNR / `>= 10 dB` Test Accuracy | **50.59% / 79.15%** | Macro F1: `0.5370` / `0.7850`; Family: `92.00%`; Selective (`tau=0.60`): **`98.18%`** |
| **PyTorch 1D-CNN** (`AMC1DCNN`, raw IQ) | All-SNR / `>= 10 dB` Test Accuracy | **50.22% / 77.53%** | Macro F1: `0.5310` / `0.7695`; Selective (`tau=0.60`): `97.38%` (`>= 10 dB`) |
| **Hybrid HistGB** (`51-feat` + matched sim) | All-SNR / `>= 10 dB` Test Accuracy | **45.81% / 75.89%** | Family: `90.17%`; Selective (`tau=0.60`): `94.16%` (`>= 10 dB`) |
| **Random Forest** (Track A, 11 classes) | All-SNR Test Accuracy | **43.63%** | Macro F1: `0.4632` (`72.88%` at `SNR >= 10 dB`, `74.61%` at `+18 dB`) |
| **Random Forest** (Track B, 6 classes) | All-SNR Test Accuracy | **51.03%** | Overlapping project classes (`AM-DSB`, `WBFM`, `BPSK`, `QPSK`, `8PSK`, `QAM16`) |
| **SVM (RBF)** (`n=22,000` subsample) | All-SNR Test Accuracy | **42.45%** | Macro F1: `0.4579` (`74.55%` at `+14 dB`) |
| **Isolation Forest** | Normal Test FPR / Novelty AUROC | **3.17% / 0.8091** | Held-out novelty (`AM-SSB`, `PAM4`); injected `burst`: `100.0%`, `cw_spur`: `32.67%` |

### Dataset License & Retraining
- **Dataset:** DeepSig RadioML 2016.10A — **CC BY-NC-SA 4.0** (non-commercial academic use with attribution). The raw and converted datasets are excluded from Git; models shipped in `backend/trained_models/` were trained on CC BY-NC-SA 4.0 data.
- **Citation:** T. J. O'Shea and N. E. West, "Radio machine learning dataset generation with GNU Radio," in *Proc. 6th GNU Radio Conference (GRCon16)*, 2016.
- **Retrain locally:** Download `RML2016.10a.tar.bz2` from `https://www.deepsig.ai/datasets/` into `backend/datasets/raw/`, then run `make dataset-convert && make features && make train-radioml`.

---

## Limitations

See [docs/limitations.md](docs/limitations.md):
1. Operates on pre-recorded or synthetically generated IQ captures only (no live SDR hardware).
2. Modulation classification is **not** device, drone, or threat identification.
3. Models are trained on synthetic data; real-world multipath fading and hardware impairments will reduce accuracy.
4. Frequencies are baseband offsets unless a center frequency is supplied; power and SNR are uncalibrated relative estimates.
5. An anomaly flag only indicates statistical deviation from the synthetic training distribution, not malicious activity.

---

## Project Structure

```text
├── backend/
│   ├── alembic/              # Alembic migrations (0001_initial_schema, 0002_add_user_id)
│   ├── app/
│   │   ├── api/              # FastAPI routers (health, signals, dsp_plots, samples, ml, analysis, history)
│   │   ├── core/             # Config, dependencies, constants, error handlers
│   │   ├── database/         # PostgreSQL engine & session management
│   │   ├── dsp/              # Generators, loaders, preprocessing, FFT, spectrogram, filtering, metrics
│   │   ├── ml/               # 51-D feature extractor, PyTorch 1D-CNN, HistGB/RF/SVM/Fusion, Isolation Forest
│   │   ├── models/           # Pydantic schemas & SQLAlchemy 2.0 ORM
│   │   └── services/         # Signal store (S3 + SHA-256), multi-signal analysis, template/Ollama/PDF reports, exports
│   ├── datasets/samples/     # 10 built-in sample files + manifest.json
│   ├── trained_models/       # Persisted .joblib / .pt models & evaluation metrics JSONs
│   └── tests/                # Pytest test suite
├── frontend/
│   ├── app/                  # Next.js App Router pages (/, /dashboard, /analyzer, /multi-signal, /classification, /anomalies, /history, /reports/[id], /welcome, /auth/*)
│   ├── components/           # Charts (Plotly.js), landing (GradientASCII, LaserFlow, VariableProximity), common UI
│   ├── lib/                  # Neon Auth server/client & unit formatters
│   ├── services/             # Typed API client
│   └── tests/                # Frontend unit tests
├── docs/                     # api-contract.md, dsp-notes.md, ml-evaluation.md, design.md, limitations.md, screenshots/
└── scripts/                  # Postgres + uploads backup/restore scripts (.sh and .ps1)
```

---

## Running Tests

```bash
# Backend tests & lint
cd backend && .venv\Scripts\python.exe -m pytest -q && .venv\Scripts\python.exe -m ruff check app tests

# Frontend tests & lint
cd frontend && npm test && npm run lint
```
