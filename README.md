# RF Spectrum Intelligence Platform

> **B.Tech Project 1** — Supervised by **Dr. Sanjay Patidar**  
> **Team:** Yug (`23/SE/181`) · Rohit Kumar (`23/SE/129`)

A full-stack radio frequency (IQ) signal analysis, automatic modulation classification, and statistical anomaly detection workbench built with **Next.js 16**, **FastAPI**, **SciPy/NumPy**, **scikit-learn**, and **Neon** (Lakebase Postgres, Object Storage, and Managed Auth with Google OAuth).

---

## Showcase

### Landing Page & Interactive Demo Workbench
![Landing Page](docs/screenshots/landing-page.jpg)

### Live Signal Analyzer (Spectrum, Welch PSD & Inferno Waterfall)
![Signal Analyzer Workbench](docs/screenshots/analyzer-workbench.jpg)

---

## Key Features

- **Multi-Format IQ Ingestion & Validation:** Upload `.npy`, `.npz`, `.csv` (`I,Q`), and `.complex64` (interleaved float32) captures up to 100 MB, load 10 built-in samples, or synthesize deterministic test signals across 7 classes (`AM`, `FM`, `BPSK`, `QPSK`, `8PSK`, `16QAM`, `Noise`) with optional anomaly injections (`cw_spur`, `burst`, `wideband_jammer`).
- **Real-Time DSP Engine (`< 2 s` for 1M samples):**
  - Hann-windowed FFT magnitude spectrum and two-sided Welch PSD (`fftshift` preserved).
  - Percentile-scaled **Inferno Spectrogram / Waterfall** (up to `400 × 512` bins, configurable FFT size).
  - Min/max-preserving waveform decimation and power-normalized IQ constellation plots with Plotly.js PNG export.
  - Quality metrics: estimated SNR (with confidence level), peak frequency offset, 99% occupied bandwidth, `-3 dB` bandwidth, relative signal power, mean/variance, spectral entropy, and PAPR.
- **ML Modulation Classification:**
  - 29 scale-invariant amplitude, instantaneous frequency, higher-order cumulant (`|C20|`, `|C40|`, `|C41|`, `|C42|`), spectral, and constellation-radius features.
  - **Random Forest** (primary) and **RBF SVM** trained on 10,500 grouped synthetic recordings (`70% / 15% / 15%` split by `recording_id` to prevent data leakage).
  - Dedicated Model Evaluation page with confusion matrix heatmap, per-class precision/recall/F1, and **Accuracy-vs-SNR** curves (`-10` to `20` dB).
- **Statistical Anomaly Detection:**
  - **Isolation Forest** trained on in-distribution signals (`SNR >= -5 dB` and `Noise`), returning normalized `[0, 1]` scores, threshold comparison, and top-5 heuristic z-score feature attributions.
- **Template Reports, History & Comparison:**
  - Deterministic plain-English intelligence reports (Executive Summary + Bullet Findings) downloadable as **Markdown** or **JSON**.
  - Filterable analysis history, **side-by-side 2-signal spectrum overlay & metric comparison**, and **CSV / JSON** exports.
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

## ML Evaluation Summary

Evaluated on held-out test splits grouped strictly by `recording_id` (see [docs/ml-evaluation.md](docs/ml-evaluation.md)):

| Model / Detector | Metric | Value | Notes |
|---|---|---|---|
| **Random Forest** | Held-out Test Accuracy | **79.17%** | Macro F1: `0.7922` (10,500 recordings, `-10` to `20` dB SNR) |
| **Random Forest** | High-SNR (`20 dB`) Accuracy | **99.17%** | Degrades smoothly to `38.12%` at `-10 dB` |
| **SVM (RBF)** | Held-out Test Accuracy | **79.05%** | Macro F1: `0.7898` |
| **Isolation Forest** | Normal Test FPR | **2.15%** | `cw_spur`: `87.78%`, `burst`: `100.0%`, `wideband_jammer`: `0.0%` |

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
│   │   ├── ml/               # Feature extractor, dataset builder, RF/SVM classifiers, Isolation Forest
│   │   ├── models/           # Pydantic schemas & SQLAlchemy 2.0 ORM
│   │   └── services/         # Signal store (S3 + SHA-256), analysis, template reports, CSV/JSON exports
│   ├── datasets/samples/     # 10 built-in sample files + manifest.json
│   ├── trained_models/       # Persisted .joblib models & evaluation_metrics.json
│   └── tests/                # Pytest test suite (53 tests)
├── frontend/
│   ├── app/                  # Next.js App Router pages (/, /dashboard, /analyzer, /classification, /anomalies, /history, /reports/[id], /welcome, /auth/*)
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
