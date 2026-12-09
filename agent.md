# AGENT.md — RF Spectrum Intelligence Platform

> Instructions for any AI coding agent working on this repository.
> Read this file completely before writing code. Read `PROGRESS.md` second. Update `PROGRESS.md` after every completed task.

---

## 0. Mission

Build a **free, fully local, working web application** that analyses radio (IQ) signals.

A user can:
1. Upload an IQ file, pick a built-in sample, or generate a synthetic signal.
2. The backend runs DSP (FFT, Welch PSD, spectrogram, quality metrics).
3. An ML model classifies the modulation; an anomaly model flags unusual signals.
4. A template-based report explains the results in plain English.
5. Results are saved, compared, and exported (JSON / CSV / report download).

**Hard constraints**
- Cost: **zero**. No paid APIs, no cloud services, no API keys. No ChatGPT/Gemini/Claude API calls in the app.
- Hardware: none. Works on pre-recorded and simulated IQ data only.
- Runs on `localhost` on a normal laptop (no GPU needed).
- Must actually **run end-to-end**. A mockup or hard-coded numbers is a failure. Every number shown in the UI must come from real computation.
- Scope: **signal intelligence**, not drone detection. Never claim a signal is a drone or malicious. An anomaly only means "unusual compared to the training distribution".

**Tech stack (fixed — do not substitute)**

| Layer | Tools |
|---|---|
| Frontend | Next.js (App Router) + TypeScript, Tailwind CSS, Plotly.js via `react-plotly.js` |
| Backend | Python 3.11+, FastAPI, Pydantic, Uvicorn |
| DSP | NumPy, SciPy (`scipy.signal`, `scipy.fft`) |
| ML | scikit-learn (Random Forest, SVM, Isolation Forest, optionally K-Means), joblib |
| Data | Pandas, PostgreSQL via SQLAlchemy 2.0, Alembic, psycopg 3 |
| Tests | Pytest (backend), Vitest or Jest + Playwright optional (frontend) |
| Optional later | PyTorch 1D-CNN, Ollama local LLM |

Do **not** add PyTorch, Docker, Redis, Celery, or microservices in the MVP.

---

## 1. Working rules for the agent

1. **Contracts first.** Before implementing anything, write `docs/api-contract.md` and the Pydantic schemas (Section 5). Backend and frontend must both conform to them. Do not change a schema without updating the contract doc, the Pydantic model, the TypeScript type, and `PROGRESS.md`.
2. **One phase at a time.** Follow Section 9 in order. Do not start a phase until the previous one passes its acceptance checks.
3. **Verify, don't assume.** After writing code, run it. Run tests. Hit the endpoint with `curl`. Open the page. Fix failures before moving on.
4. **Never fake results.** No hard-coded metrics, accuracy numbers, or sample outputs in the UI or in reports. The screenshots the user supplied are *illustrative references from other websites*; use them only as layout inspiration. Do not embed or hotlink them.
5. **Small, reviewable commits.** One logical change per commit, conventional messages (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
6. **Type everything.** Python type hints on all public functions; TypeScript `strict: true`; no `any` unless justified with a comment.
7. **Deterministic.** All random generation takes a `seed`. Fixed seeds in training and tests.
8. **Be honest in the UI.** Show limitations (Section 11) where relevant: model trained on synthetic data, SNR is an estimate, frequencies are baseband offsets unless centre frequency is given.
9. **Don't invent library behaviour.** If unsure about a SciPy / scikit-learn / Plotly / Next.js API, check the installed version's docs or inspect the package. Pin versions after install (`pip freeze > requirements.txt`, lockfile for npm).
10. **Update `PROGRESS.md`** at the end of every task: tick checkboxes, add a session-log entry, note decisions, blockers, and the exact next step.
11. **Ask before deviating.** If a requirement is impossible or ambiguous, record it in `PROGRESS.md` under "Open questions" and pick the simplest safe option.

### Agent roles (use if working in parallel; otherwise one agent plays all roles in sequence)

| Role | Owns | Must not touch |
|---|---|---|
| Backend architect | `backend/app/api`, `core`, `database`, `models`, `services`, `main.py` | `dsp/`, `ml/` internals |
| DSP engineer | `backend/app/dsp`, signal generators, `tests/test_dsp*` | frontend |
| ML engineer | `backend/app/ml`, training scripts, `trained_models/`, evaluation | API route files |
| Frontend developer | `frontend/` | backend code |
| Integration & QA / reviewer | tests, README, scripts, code review of all others | owns no feature code |

The reviewer reads every merged change and checks it against this file.

---

## 2. Repository layout

```
rf-spectrum-intelligence/
├── AGENT.md
├── PROGRESS.md
├── README.md
├── .gitignore
├── docker-compose.yml
├── .env.example
├── Makefile                      # or scripts/ — dev, test, train, lint shortcuts
├── scripts/                      # backup.sh / backup.ps1 / restore.sh / restore.ps1
├── docs/
│   ├── api-contract.md
│   ├── dsp-notes.md              # formulas + assumptions
│   ├── ml-evaluation.md          # generated metrics + discussion
│   └── limitations.md
├── backend/
│   ├── alembic/                  # Alembic migrations
│   ├── alembic.ini
│   ├── requirements.txt
│   ├── pyproject.toml            # ruff/black/pytest config
│   ├── app/
│   │   ├── main.py               # FastAPI app, CORS, router registration
│   │   ├── core/                 # config.py, logging, errors, constants
│   │   ├── api/                  # routers: signals, analysis, ml, history, samples, health
│   │   ├── models/               # Pydantic schemas AND SQLAlchemy ORM (models/schemas.py, models/orm.py)
│   │   ├── database/             # engine, session, init
│   │   ├── services/             # signal_store, analysis_service, report_service, export_service
│   │   ├── dsp/
│   │   │   ├── generators.py     # synthetic IQ: AM, FM, BPSK, QPSK, 8PSK, 16QAM, noise, anomalies
│   │   │   ├── loaders.py        # .npy .npz .csv .complex64 loading + validation
│   │   │   ├── preprocessing.py  # DC removal, power normalisation, windowing
│   │   │   ├── fft.py
│   │   │   ├── spectrogram.py
│   │   │   ├── filtering.py
│   │   │   └── metrics.py        # SNR, bandwidth, power, entropy, PAPR, ...
│   │   └── ml/
│   │       ├── features.py       # feature vector extraction
│   │       ├── dataset.py        # synthetic dataset builder + (optional) RadioML loader
│   │       ├── classifier.py     # train / load / predict (RF + SVM)
│   │       ├── anomaly.py        # Isolation Forest + feature attribution
│   │       ├── evaluation.py     # metrics, confusion matrix, per-SNR curves
│   │       └── train.py          # CLI: python -m app.ml.train
│   ├── datasets/                 # generated/downloaded data (git-ignored except samples/)
│   │   └── samples/              # ~8–12 small built-in sample files (committed)
│   ├── trained_models/           # .joblib + metadata .json (committed if < ~25 MB)
│   ├── storage/                  # uploaded files + sqlite db (git-ignored)
│   └── tests/
└── frontend/
    ├── package.json
    ├── app/
    │   ├── layout.tsx
    │   ├── dashboard/page.tsx
    │   ├── analyzer/page.tsx
    │   ├── analyzer/[id]/page.tsx
    │   ├── classification/page.tsx
    │   ├── anomalies/page.tsx
    │   ├── history/page.tsx
    │   └── reports/[id]/page.tsx
    ├── components/
    │   ├── charts/               # WaveformChart, SpectrumChart, SpectrogramChart, ConstellationChart, ConfusionMatrix, SnrCurve
    │   ├── dashboard/
    │   ├── analyzer/             # UploadPanel, SampleGrid, GeneratorForm, MetricsGrid
    │   └── common/               # Shell, Nav, Card, EmptyState, ErrorState, Spinner
    ├── services/                 # typed API client (api.ts), react hooks
    ├── types/                    # TypeScript mirrors of backend schemas
    └── lib/
```

`.gitignore` must exclude: `node_modules`, `.next`, `__pycache__`, `.venv`, `backend/storage/`, `backend/datasets/*` (except `samples/`), `*.pyc`, `.env*`.

---

## 3. Environment setup

```bash
# Backend
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" python-multipart numpy scipy scikit-learn pandas \
            sqlalchemy "psycopg[binary]" alembic pydantic pydantic-settings joblib pytest httpx ruff
pip freeze > requirements.txt      # pin what actually installed

# Frontend
cd ../frontend
npx create-next-app@latest . --typescript --tailwind --app --eslint
npm install plotly.js-dist-min react-plotly.js
npm install -D @types/react-plotly.js
```

Dev commands (put in `Makefile` or `scripts/`):

| Command | Action |
|---|---|
| `make backend` | `uvicorn app.main:app --reload --port 8000` (from `backend/`) |
| `make frontend` | `npm run dev` (port 3000) |
| `make train` | `python -m app.ml.train` |
| `make test` | `pytest -q` in backend |
| `make samples` | regenerate built-in sample signals |

Frontend env: `NEXT_PUBLIC_API_URL=http://localhost:8000` in `.env.local` (and a committed `.env.example`).

Backend CORS: allow `http://localhost:3000` and `http://127.0.0.1:3000`.

---

## 4. Domain background the agent must respect

### IQ signals
A recording is a complex array `x[n] = I[n] + jQ[n]` at sample rate `fs` (Hz). Baseband frequencies run from `-fs/2` to `+fs/2`. Absolute RF frequency = `centre_freq + baseband_offset`; if `centre_freq` is unknown, report baseband offsets only.

### Supported input formats

| Ext | Layout | Notes |
|---|---|---|
| `.npy` | complex64/128 array, **or** real array shaped `(N, 2)` or `(2, N)` | Load with `allow_pickle=False` |
| `.npz` | must contain key `iq` (complex or 2-channel real); optional `fs`, `center_freq` | Load with `allow_pickle=False`; reject if no usable key |
| `.csv` | header or two numeric columns I, Q (accept names `i,q` / `I,Q` / `in_phase,quadrature`) | Use pandas; reject non-numeric/NaN-heavy files |
| `.complex64` | raw interleaved float32 `I0,Q0,I1,Q1,...`, little-endian | `np.fromfile(..., dtype=np.complex64)`; size must be a multiple of 8 bytes |

Validation rules (return HTTP 422 with a clear message):
- Reject unknown extensions, empty files, `NaN`/`inf` samples, fewer than 1,024 samples, `fs <= 0`.
- Max upload size: **100 MB** (configurable in `core/config.py`). Never load pickles.
- Store uploads under `backend/storage/uploads/<uuid>.<ext>`; never trust the client filename (sanitise it, store original name only as metadata).
- For analysis, use at most `MAX_ANALYSIS_SAMPLES = 2**20` samples (first segment, or a user-selected window). For plots, always **downsample server-side** (see 6.4).
- `sample_rate_hz` is required (from file metadata or user input). The UI must ask for it if it can't be inferred. `center_freq_hz` optional.

### Core DSP definitions (implement exactly; document in `docs/dsp-notes.md`)
- **Preprocessing:** remove DC (`x -= mean(x)`), normalise to unit average power (`x /= sqrt(mean(|x|^2))`) for ML features. Keep the raw (un-normalised) copy for power metrics.
- **FFT spectrum:** apply a Hann window, `fft.fftshift(fft.fft(x*w))`, magnitude in dB (`20*log10(|X|+eps)`) normalised by window gain; frequency axis `fftshift(fftfreq(N, 1/fs))`.
- **PSD:** `scipy.signal.welch(x, fs=fs, nperseg=min(4096, N), noverlap=nperseg//2, window="hann", return_onesided=False, detrend=False, scaling="density")`, then `fftshift` both outputs. Output in dB/Hz (relative units unless calibrated).
- **Spectrogram:** `scipy.signal.spectrogram` (or `ShortTime FFT`) with `nperseg` default 256 (configurable 64–2048), 50–75 % overlap, Hann, `return_onesided=False`, `fftshift` along frequency axis.
- **Noise floor:** median of PSD in linear units (robust when the signal occupies a small part of the band). Note the failure mode: if the signal fills most of the band, the median is biased high → SNR is under-estimated. Flag with `snr_confidence: "low"`.
- **SNR estimate (dB):** `signal_power = sum(PSD_bins above (noise_floor × 2)) × Δf − noise_floor × Δf × n_bins_above`; `noise_power = noise_floor × Δf × n_bins_above`; SNR = `10*log10(signal_power / noise_power)`. Clip to `[-30, 60]`. If no bins exceed threshold → SNR = `-inf` reported as `null` and status "no signal detected".
- **Peak frequency:** frequency of the max PSD bin (Hz offset), with parabolic interpolation optional.
- **Occupied bandwidth (99 %):** after subtracting noise floor, find smallest contiguous-around-peak frequency span containing 99 % of remaining power. Also report −3 dB and −20 dB bandwidth.
- **Signal power:** mean `|x|^2` (raw units) and in dBFS-like `10*log10(power)` (relative; no absolute dBm claim).
- **Mean / variance:** of I and Q separately, and of `|x|`.
- **Spectral entropy:** normalise PSD to a probability distribution `p`, entropy `-Σ p log2 p`, divide by `log2(len(p))` → `[0, 1]`.
- **PAPR (dB):** `10*log10(max|x|^2 / mean|x|^2)`.

### ML features (≈ 30 numbers; extend in `features.py`, keep order fixed and stored in model metadata)
Computed on the power-normalised signal:
1. **Instantaneous amplitude** `a = |x|`: mean, std, skewness, kurtosis, `std/mean`, max/mean.
2. **Instantaneous phase/frequency:** `φ = unwrap(angle(x))`; `f_inst = diff(φ)·fs/(2π)` normalised by `fs`; std, kurtosis, and max abs of `f_inst`.
3. **Higher-order cumulants** (standard AMC features), with `x` zero-mean and unit power:
   `C20 = E[x²]`, `C21 = E[|x|²]`, `C40 = E[x⁴] − 3·E[x²]²`, `C41 = E[x³x*] − 3·E[x²]·E[|x|²]`, `C42 = E[|x|⁴] − |E[x²]|² − 2·E[|x|²]²`. Use `|C20|, |C40|, |C41|, |C42|` (magnitudes) — these are sensitive to constellation shape and mostly independent of carrier phase.
4. **Spectral:** spectral entropy, normalised 99 % bandwidth (÷ fs), spectral flatness (`scipy.stats.gmean/mean` of PSD), spectral kurtosis, peak-to-median PSD ratio (dB), number of PSD peaks above 10 dB over floor (`scipy.signal.find_peaks`).
5. **Quality:** PAPR, estimated SNR (clipped).
6. **Constellation proxy:** after normalising, histogram of `|x|` radii (e.g. 8 bins) — helps PSK vs QAM.

All features must be finite; replace `NaN/inf` with 0 and log a warning. Unit-test that features are invariant to constant amplitude scaling and to a random constant phase rotation (for the cumulant-magnitude features).

---

## 5. Data contracts (Pydantic ↔ TypeScript)

Define in `backend/app/models/schemas.py` and mirror in `frontend/types/api.ts`.

```python
class SignalMeta(BaseModel):
    id: str                       # uuid4
    name: str                     # display name
    source: Literal["upload", "sample", "generated"]
    file_format: str | None       # "npy" | "npz" | "csv" | "complex64" | None
    num_samples: int
    sample_rate_hz: float
    center_freq_hz: float | None
    duration_s: float
    created_at: datetime
    true_label: str | None        # only for samples/generated; never shown as a "prediction"

class GenerateRequest(BaseModel):
    modulation: Literal["AM","FM","BPSK","QPSK","8PSK","16QAM","Noise"]
    snr_db: float = Field(ge=-20, le=40)
    num_samples: int = Field(default=8192, ge=1024, le=2**20)
    sample_rate_hz: float = 1_000_000
    seed: int | None = None
    extra: Literal["none","cw_spur","burst","wideband_jammer"] = "none"   # anomaly injection

class SignalMetrics(BaseModel):
    snr_db: float | None
    snr_confidence: Literal["high","medium","low"]
    peak_freq_hz: float
    bandwidth_99_hz: float
    bandwidth_3db_hz: float
    signal_power_db: float
    mean_i: float; mean_q: float; var_i: float; var_q: float
    spectral_entropy: float
    papr_db: float

class SpectrumResponse(BaseModel):
    freq_hz: list[float]          # ≤ 2048 points, baseband offsets (+center_freq if known, flagged by `absolute`)
    magnitude_db: list[float]
    psd_db: list[float]
    absolute: bool

class SpectrogramResponse(BaseModel):
    time_s: list[float]           # ≤ 400
    freq_hz: list[float]          # ≤ 512
    power_db: list[list[float]]   # [len(time)][len(freq)] or documented transposed; keep consistent!

class WaveformResponse(BaseModel):
    time_s: list[float]; i: list[float]; q: list[float]; magnitude: list[float]   # ≤ 5000 pts, min/max-preserving decimation

class ConstellationResponse(BaseModel):
    i: list[float]; q: list[float]    # ≤ 4000 points, after power normalisation

class ClassProbability(BaseModel):
    label: str; probability: float

class ClassificationResult(BaseModel):
    model: Literal["random_forest","svm"]
    predicted: str
    confidence: float
    probabilities: list[ClassProbability]   # sorted desc, sums to ~1
    top_features: list[tuple[str, float]]   # feature importance or contribution (RF only)
    warnings: list[str]                     # e.g. "SNR below training range"

class AnomalyResult(BaseModel):
    is_anomaly: bool
    score: float                 # normalised 0–1, higher = more unusual
    threshold: float
    contributing_features: list[dict]   # [{name, value, z_score}] top 3–5
    disclaimer: str              # fixed text: anomaly ≠ malicious

class AnalysisReport(BaseModel):
    id: str; signal_id: str; created_at: datetime
    metrics: SignalMetrics
    classification: ClassificationResult
    anomaly: AnomalyResult
    summary_text: str            # template-generated
    findings: list[str]
```

All list payloads for plots must be size-bounded (see 6.4). All responses use JSON; errors use `{ "detail": "<human-readable message>", "code": "<machine_code>" }`.

### API endpoints

| Method & path | Purpose |
|---|---|
| `GET /api/health` | `{status, version, models_loaded}` |
| `POST /api/signals/upload` | multipart: `file`, `sample_rate_hz` (form), `center_freq_hz?`, `name?` → `SignalMeta` |
| `POST /api/signals/generate` | `GenerateRequest` → `SignalMeta` |
| `GET /api/samples` | list built-in samples |
| `POST /api/samples/{name}/load` | register a built-in sample as a signal → `SignalMeta` |
| `GET /api/signals` | list signals (paginated: `limit`, `offset`) |
| `GET /api/signals/{id}` | metadata |
| `DELETE /api/signals/{id}` | delete signal + its analyses |
| `POST /api/signals/{id}/analyze` | run DSP + classify + anomaly + report → `AnalysisReport` (also persists) |
| `GET /api/signals/{id}/waveform` | `WaveformResponse` (query: `start_s`, `end_s`) |
| `GET /api/signals/{id}/spectrum` | `SpectrumResponse` (query: `f_min`, `f_max` optional) |
| `GET /api/signals/{id}/spectrogram` | `SpectrogramResponse` (query: `nperseg`, `overlap`) |
| `GET /api/signals/{id}/constellation` | `ConstellationResponse` |
| `POST /api/signals/{id}/classify` | `?model=random_forest\|svm` → `ClassificationResult` |
| `POST /api/signals/{id}/detect-anomalies` | `AnomalyResult` |
| `GET /api/signals/{id}/report` | latest `AnalysisReport`; `?format=json\|md` |
| `GET /api/history` | past analyses (filter by `label`, `anomaly`, date; paginated) |
| `GET /api/history/export` | `?format=csv\|json` |
| `POST /api/compare` | body `{signal_ids: [a, b]}` → side-by-side metrics + spectra overlay |
| `GET /api/models/metrics` | stored evaluation: accuracy, precision/recall/F1 per class, confusion matrix, per-SNR accuracy, model comparison |
| `GET /api/stats` | dashboard counts: total signals, class distribution, anomaly count, recent activity |

Use FastAPI's automatic docs at `/docs`; make sure every endpoint has `response_model`, tags, summaries.

---

## 6. Backend implementation specs

### 6.1 Synthetic generators (`dsp/generators.py`)
All return `np.complex64`, unit average power **before** noise, then add complex AWGN so that SNR (in the signal's own bandwidth, defined here as total signal power / total noise power at the sample rate) equals the requested value.

| Class | Spec |
|---|---|
| AM | message = sum of 1–3 random tones (200 Hz–5 kHz scaled to fs) ; `x = (1 + m·msg)·exp(j2π f_c n/fs)` with modulation index `m ∈ [0.3, 0.9]`, random carrier offset |
| FM | message as above; frequency deviation random in a range that keeps the signal inside Nyquist; `φ = 2π·kf·cumsum(msg)/fs` |
| BPSK / QPSK / 8PSK / 16QAM | random symbols, `sps` random in `{4, 8, 16}`, root-raised-cosine pulse shaping (roll-off random 0.2–0.5, span 8–10 symbols), random carrier frequency offset (±2–5 % of fs), random initial phase, tiny random timing offset |
| Noise | complex Gaussian only |
| Anomalies (`extra`) | `cw_spur`: strong narrow tone at random freq (+10–25 dB over signal); `burst`: strong power burst occupying 5–20 % of duration; `wideband_jammer`: wideband Gaussian noise 10–20 dB above the signal |

Required: `generate(modulation, snr_db, n, fs, seed, extra) -> (iq, params_dict)`. Parameters used are returned for reproducibility and stored in metadata.

### 6.2 Loaders (`dsp/loaders.py`)
Implement per Section 4. Return `(iq: np.ndarray complex64, meta: dict)`. Raise a custom `InvalidSignalError(message, code)` mapped to HTTP 422.

### 6.3 Analysis service
`analyze(signal_id)` orchestrates: load → cap samples → preprocess → metrics → features → classification (RF default) → anomaly → report text → persist (SQLite) → return `AnalysisReport`. Cache computed arrays (spectrum/spectrogram) on disk or in an LRU keyed by `(signal_id, params)` to keep the UI responsive. CPU-heavy work must not block the event loop: use normal `def` endpoints (FastAPI threads them) or `run_in_threadpool`.

### 6.4 Plot payload limits
- Waveform ≤ 5,000 points: min/max-bucket decimation (keep peaks).
- Spectrum ≤ 2,048 points.
- Spectrogram ≤ 400 time bins × 512 frequency bins (average-pool or max-pool the rest).
- Constellation ≤ 4,000 random points (seeded).
- Round floats to 4–6 significant digits before serialising.
- Target: any analysis endpoint returns in **< 2 s** for a 1 M-sample file on a laptop.

### 6.5 Database (PostgreSQL via SQLAlchemy + Alembic — see `DATABASE.md`)
Schema, soft-delete/purge, SHA-256 `DATA_DIR` storage, and Alembic migrations are defined in `DATABASE.md`. Tables: `signals`, `analyses`, `model_runs` using `UUID`, `TIMESTAMPTZ`, and `JSONB`. Never fall back to SQLite.

### 6.6 Report generator (`services/report_service.py`) — template based
Convert structured results into readable text using **rules and string templates**, no LLM. Required behaviours:
- Map class → plain description (e.g. "FM-like: frequency-modulated characteristics").
- Qualitative buckets: SNR `<0 dB` very low / `0–10` low / `10–20` moderate / `>20` high; bandwidth narrow/medium/wide relative to fs; confidence `<50 %` low / `50–80 %` moderate / `>80 %` high.
- If top-2 probabilities differ by < 15 percentage points, mention the second candidate.
- If confidence is low or SNR is outside the trained range, say the result is uncertain.
- Anomaly paragraph names the top contributing features in plain words and always includes the disclaimer.
- Output both a short summary (≤ 3 sentences) and a list of bullet findings. Also expose Markdown export.
- Keep the module structured so an optional Ollama backend can be added later behind a feature flag (`REPORT_BACKEND=template|ollama`); **default and tested path is `template`**.

### 6.7 Exports
- History CSV columns: `analysis_id, signal_name, created_at, predicted, confidence, snr_db, bandwidth_99_hz, peak_freq_hz, anomaly, anomaly_score`.
- JSON: full `AnalysisReport` list.
- Report download: Markdown (`.md`) and JSON. (PDF is optional and out of MVP scope.)

---

## 7. Machine learning specs

### 7.1 Dataset (`ml/dataset.py`)
- Classes (fixed order, stored in metadata): `["AM","FM","BPSK","QPSK","8PSK","16QAM","Noise"]`.
- Generate **≥ 1,500 recordings per class** (≥ 10,500 total), each with a unique `recording_id`, random SNR uniform in **[-10, 20] dB**, `num_samples` 4096 (fixed for training), `fs` = 1 MHz default plus some variation (e.g. 0.5–2 MHz) so features don't hard-lock to one rate. Noise class has no meaningful SNR (store `nan` and exclude from per-SNR curves, or evaluate with matched power).
- Store as a Parquet/CSV of **features + labels + recording_id + snr_db**; don't store raw IQ for all samples.
- **Leakage prevention (mandatory):** split by `recording_id` (and, if windows are cut from one recording, all windows of a recording stay in the same split). Use 70 / 15 / 15 train / validation / test with a fixed seed and stratification by class. Fit scalers/imputers on train only. Never tune on the test set.
- Optional external check: **RadioML 2016.10A** (check licence and download terms before use; it is typically non-commercial). It is a Python pickle (`encoding="latin1"`) of a dict keyed by `(modulation, snr)` → array `(N, 2, 128)` of I/Q. Only evaluate on overlapping classes (8PSK, BPSK, QPSK, QAM16→16QAM, AM-DSB→AM, WBFM→FM). Treat as **evaluation-only**, never mixed into training, and don't commit the file. Because windows are 128 samples, features must handle short signals. This step is **optional** — skip if download is unavailable, and note it in `PROGRESS.md`.

### 7.2 Models (`ml/classifier.py`)
- **Random Forest** (primary, essential): `RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)`. Tune a few hyperparameters (`max_depth`, `min_samples_leaf`) using the **validation** set only.
- **SVM** (optional second model): `Pipeline(StandardScaler, SVC(kernel="rbf", probability=True, class_weight="balanced"))`.
- Persist with `joblib` to `backend/trained_models/` along with `<name>.meta.json`: class order, feature names, training date, sklearn version, dataset size, SNR range, metrics. On load, **verify** feature-name list and sklearn major version; if mismatched, raise a clear error instead of silently predicting.
- `predict(iq, fs, model)` returns `ClassificationResult`; add warnings when estimated SNR < −10 dB, `fs` or length is outside the trained range, or confidence < 0.5.
- The server must start even if no model exists: endpoints return 503 with message "No trained model. Run `make train`." and the UI shows that state. Training must complete on a laptop in a few minutes.

### 7.3 Anomaly detection (`ml/anomaly.py`)
- `IsolationForest(n_estimators=200, contamination=0.03, random_state=42)` trained on **in-distribution** feature vectors (all 7 classes, training split only, SNR ≥ −5 dB) after `StandardScaler`.
- Convert `-decision_function` to a normalised 0–1 score using training-set min/max (clip). Store threshold from the chosen contamination.
- **Attribution:** compute per-feature z-scores vs. training mean/std; return top 3–5 by absolute z. State plainly this is a heuristic explanation.
- Evaluate: false-positive rate on held-out normal test signals; detection rate on injected anomalies (`cw_spur`, `burst`, `wideband_jammer`) at several SNRs. Report both in `docs/ml-evaluation.md`. Do not claim anything beyond what these tests show.
- Always return the fixed disclaimer: "An anomaly means the signal looks unusual compared with the training data. It does not indicate malicious activity."

### 7.4 Evaluation (`ml/evaluation.py`)
Produce and save to JSON (served by `/api/models/metrics`):
- Overall accuracy; per-class precision, recall, F1; macro/weighted F1.
- Confusion matrix (test split), normalised and raw.
- **Accuracy vs SNR** at −10, −5, 0, 5, 10, 20 dB (generate dedicated test recordings per SNR bin, new seeds, unseen recording IDs).
- RF vs SVM comparison table.
- Feature importances (RF).
- Anomaly metrics (7.3).
- Write a short, honest `docs/ml-evaluation.md` from real numbers, including the caveat that synthetic data is easier than real RF.

Expectation guardrail: if accuracy on the test split is suspiciously perfect (≥ 99.5 % at all SNRs including −10 dB), investigate for leakage or a trivially separable generator before reporting. Low-SNR accuracy **should** degrade; if it doesn't, something is wrong.

### 7.5 Advanced (post-MVP, only after Version 2 is done)
1D-CNN on raw IQ (PyTorch, optional dependency, separate `requirements-ml-extra.txt`), K-Means exploration, signal comparison improvements, multi-signal analysis, Ollama-backed reports. None of these may break the base install.

---

## 8. Frontend specification

### 8.1 Design direction
Apply the `frontend-design` skill principles (distinctive, intentional, not templated):
- Subject: an RF engineer's analysis workbench. The visual vocabulary is **spectrum analyzers / SDR waterfalls / lab instruments**, not a generic SaaS card grid. The user's reference screenshots use a dark theme; keep a dark UI, but make deliberate choices.
- Before coding, write a short **design plan** in `docs/design.md` (palette of 4–6 named hex values, type roles, layout concept, principles) and review it for generic defaults. Suggested starting point (adjust if the plan review says so):
  - Palette: graphite background, a slightly lighter panel tone, one phosphor-teal signal accent, one amber for warnings, one coral for anomalies, muted blue-grey text for secondary info. Avoid gradient washes and uniform identical rounded cards.
  - Type: one distinctive sans for UI text (via `next/font`), and a monospace **only for numeric instrument readouts** (frequencies, dB values).
  - Spectrogram colour map must be perceptually sensible (e.g. Viridis/Inferno/Turbo in Plotly), not a hand-rolled rainbow.
  - The memorable element: the **spectrogram/waterfall + spectrum pair** as the hero of the Analyzer page, large and interactive. Keep everything else quiet.
- Quality floor: responsive to mobile widths (charts scroll/resize), visible keyboard focus, `prefers-reduced-motion` respected, sufficient contrast, ARIA labels on charts and controls.
- Copy: plain language, sentence case, active voice. Errors say what went wrong and how to fix it. Empty states invite action ("Upload a signal or generate one to see its spectrum").

### 8.2 Pages

| Route | Contents |
|---|---|
| `/dashboard` | Totals (signals analysed, anomalies flagged), class distribution chart, recent activity list, quick actions (upload, generate, load sample). All from `/api/stats` and `/api/history`. |
| `/analyzer` | Three input modes: **Upload** (drag-and-drop + sample-rate field + optional centre frequency), **Samples** (grid of built-in files), **Generate** (modulation, SNR, samples, fs, seed, optional anomaly injection). After choosing a signal go to `/analyzer/[id]`. |
| `/analyzer/[id]` | Metadata panel; metrics grid (SNR, peak freq, bandwidth, power, entropy, PAPR); **Waveform** (I, Q, magnitude toggle; time-window selection), **Spectrum/PSD** (zoom, frequency range), **Spectrogram/Waterfall** (adjustable `nperseg`), optional **Constellation**; "Analyze" button → classification + anomaly + report; download buttons for chart PNGs (Plotly's built-in `toImage`) and report. |
| `/classification` | Predicted class, confidence, probability bar chart, RF vs SVM comparison, model evaluation: accuracy/precision/recall/F1 table, confusion matrix heatmap, **accuracy-vs-SNR line chart**, feature importance. Works on the selected signal and on stored model metrics. |
| `/anomalies` | Normal vs anomalous gauge/score, threshold, contributing features with z-scores, disclaimer, evaluation of anomaly detector (FPR/detection rate). |
| `/history` | Table of analyses with filters, select 2 rows → **compare** (overlay spectra, metrics side-by-side), export CSV/JSON. |
| `/reports/[id]` | Rendered report (summary, bullets, metrics, small spectrum/spectrogram thumbnails), download Markdown/JSON. |

### 8.3 Implementation rules
- Use `react-plotly.js` through `next/dynamic` with `{ ssr: false }` (Plotly needs `window`). Import the lightweight bundle: `import Plotly from "plotly.js-dist-min"` and `createPlotlyComponent(Plotly)` from `react-plotly.js/factory`.
- Wrap each chart in a component with props `{ data, loading, error }`; show skeleton while loading and `ErrorState` on failure.
- Typed API client in `frontend/services/api.ts` — a single `request<T>()` helper handling errors shaped `{detail, code}`. No raw `fetch` scattered across components.
- Use `AbortController` to cancel stale requests when parameters change; debounce sliders (~250 ms).
- Spectrogram uses a Plotly `heatmap` trace (not `heatmapgl`/WebGL, to stay compatible); set `zmin/zmax` from percentiles (e.g. 5th–99th) for good contrast.
- Format numbers with units: `fmtHz(200000) → "200 kHz"`, `fmtDb`. Unit-test formatters.
- Persist nothing in `localStorage` that matters; the backend DB is the source of truth.
- Show the disclaimers: "Estimates, not calibrated measurements", "Model trained on synthetic data".

---

## 9. Build plan — execute in this order

Each phase ends with the **acceptance checks**. Don't continue until they pass. Update `PROGRESS.md` after each phase.

### Phase 0 — Foundations (~0.5 day)
- Create repo structure, `.gitignore`, `README` stub, `Makefile`.
- Set up backend venv + frontend scaffold (Section 3).
- Write `docs/api-contract.md` and `models/schemas.py` + `frontend/types/api.ts`.
- `GET /api/health` works; Next.js page loads; frontend can call health through the API client.
- ✅ Accept: `curl localhost:8000/api/health` OK; `pytest` runs (even with 1 test); `npm run build` passes.

### Phase 1 — Synthetic generator (~1 day)
- `dsp/generators.py` for all 7 classes + anomaly injections; `dsp/preprocessing.py`.
- Tests: output dtype/length, determinism with seed, measured SNR within ±1 dB of requested (use a high-SNR check on a known tone), unit power before noise, different seeds differ, noise class has Gaussian-like statistics.
- Script `python -m app.dsp.make_samples` writes 8–12 small sample files (`.npy`, one `.csv`, one `.complex64`, one `.npz`) into `datasets/samples/` with a `manifest.json` (name, fs, true label, description).
- ✅ Accept: all generator tests green; sample files load back correctly.

### Phase 2 — Upload, loaders, storage (~1 day)
- `dsp/loaders.py`, upload/generate/list/delete/sample endpoints, PostgreSQL schema via Alembic migration, file-size and validation checks.
- Tests with `TestClient`: valid uploads for each format; rejects bad extension, NaN data, too-short data, missing sample rate, oversized file (use a small configured limit in tests), path-traversal filename.
- ✅ Accept: each of the 4 formats uploads and returns correct metadata; invalid inputs return 422 with clear messages.

### Phase 3 — DSP engine (~1 day)
- `fft.py`, `spectrogram.py`, `filtering.py` (basic low/high/band-pass FIR/Butterworth with `sosfiltfilt`), `metrics.py`.
- Endpoints: waveform, spectrum, spectrogram, constellation, with bounded payload sizes.
- Tests against known signals: a complex tone at `+100 kHz` (fs = 1 MHz) → peak within one bin of 100 kHz; two-tone resolution; white noise → high spectral entropy near 1; tone → low entropy; PAPR of a constant-envelope signal ≈ 0 dB; bandwidth of a known-width signal roughly correct; SNR estimate within ~±3 dB for tone-in-noise at several SNRs; sign of negative frequencies preserved (`fftshift` correct).
- ✅ Accept: endpoints return < 2 s for 1 M samples; all DSP tests green; documented formulas in `docs/dsp-notes.md`.

### Phase 4 — Feature extraction and classification (~1–2 days)
- `ml/features.py` (Section 4), `ml/dataset.py` (7.1), `ml/classifier.py`, `ml/evaluation.py`, `ml/train.py`.
- `python -m app.ml.train` generates the dataset, trains RF (and SVM), evaluates, writes models + metrics JSON.
- Endpoint `POST /api/signals/{id}/classify` and `GET /api/models/metrics`.
- Tests: feature vector length/order stable; invariances (scale, phase); train/test have **disjoint recording IDs** (assert); model round-trip save/load; classification of fresh high-SNR samples is well above chance; accuracy trend decreases with falling SNR; missing-model → 503.
- ✅ Accept: trained model exists; evaluation JSON has accuracy, confusion matrix, per-SNR curve; no leakage; metrics are real numbers recorded in `docs/ml-evaluation.md`.

### Phase 5 — Anomaly detection (~1 day)
- `ml/anomaly.py`, endpoint, evaluation (FPR + injected-anomaly detection rate).
- ✅ Accept: injected `cw_spur`/`burst`/`wideband_jammer` are flagged at a rate clearly above the normal-signal false-positive rate; results documented honestly (including failures).

### Phase 6 — Analysis orchestration, reports, history, exports (~1 day)
- `analysis_service`, `report_service`, `/analyze`, `/report`, `/history`, `/history/export`, `/compare`, `/stats`.
- Tests: end-to-end analyze of each class; report text includes class, SNR, bandwidth, anomaly disclaimer; report changes appropriately with confidence; CSV columns exact; JSON parseable; deleting a signal removes analyses.
- ✅ Accept: one `POST /analyze` call returns a complete `AnalysisReport`; history and exports work.

### Phase 7 — Frontend (~2 days)
Do in this order: design plan → shell/nav → Analyzer input modes → Analyzer detail charts → Classification page → Anomalies page → History + compare → Reports → Dashboard.
- Write the design plan (`docs/design.md`) first, per Section 8.1.
- Build against the **real running backend**, not mocks (except in unit tests).
- ✅ Accept: every page in 8.2 renders real data; loading, empty and error states exist; keyboard navigable; no console errors; `npm run build` and `npm run lint` pass.

### Phase 8 — Integration & QA (~1 day)
- Full manual run-through (Section 12 checklist). Fix integration bugs (CORS, payload sizes, units, type mismatches).
- Add a Playwright smoke test (optional) for the main flow: generate → analyze → view report → export.
- Performance pass: large-file upload (e.g. 50 MB `.complex64`) works without freezing the UI/API.
- Security pass: file validation, no pickles, sanitised paths, upload size limits, no secrets in repo.

### Phase 9 — Documentation & polish (~1 day)
- `README.md`: what it is, screenshots of the **real** app, quick start (3–5 commands), architecture diagram, API overview, ML evaluation summary, limitations, tech stack, project structure, how to run tests, how to retrain.
- `docs/limitations.md` (Section 11). Final review by the reviewer role.

### Post-MVP (only after everything above is ✅)
RadioML evaluation, 1D-CNN, advanced filtering UI, multi-signal analysis, Ollama reports, PDF export.

**Delivery levels**
- **MVP:** upload + generate + FFT + spectrogram + RF classification, working end-to-end.
- **Version 2:** anomaly detection, history, reports, model evaluation page.
- **Advanced:** 1D-CNN, comparison enhancements, advanced filtering, multi-signal analysis.

The Phase 0–4 result must already be a usable app before moving on.

---

## 10. Testing requirements

- Backend: `pytest -q` must pass before every commit. Aim for tests on: loaders, generators, DSP metrics, features, classifier round-trip, anomaly, report service, every API route (success + at least one failure path).
- Use fixed seeds and tolerances; don't write flaky statistical tests (use generous margins and fixed seeds).
- Frontend: formatter unit tests, API-client error handling test, and at least one component test for a chart wrapper (loading/error). `npm run build` + `npm run lint` clean.
- Lint/format: `ruff check` and `ruff format` for Python; ESLint for TypeScript.
- CI optional (free GitHub Actions): backend tests + frontend build on push.

---

## 11. Limitations (must be shown in docs and in the UI)

1. Not a live RF scanner: no SDR input; works on recorded or simulated IQ.
2. Not a drone-detection or threat-identification system. Modulation classification ≠ device identification.
3. Models trained on synthetic data; real-world recordings (fading, hardware impairments, interference) will perform worse. Accuracy numbers apply only to the described test conditions.
4. Frequencies are baseband offsets unless the centre frequency is provided; power and SNR are relative estimates without calibration.
5. SNR estimate can be biased for wideband signals filling the capture bandwidth.
6. Anomaly = statistically unusual vs. training data, nothing more.

---

## 12. Final acceptance checklist ("done" means all of these are true)

- [ ] Fresh clone → follow README → app runs locally with ≤ 6 commands, no paid service, no API key.
- [ ] Upload works for `.npy`, `.npz`, `.csv`, `.complex64`; sample-rate handling is explicit.
- [ ] Built-in samples and the generator work from the UI.
- [ ] Waveform, spectrum/PSD, spectrogram (and constellation) render interactively with zoom and PNG download.
- [ ] Metrics shown: SNR, peak freq, bandwidth, power, mean/variance, spectral entropy, PAPR.
- [ ] RF classification (+ SVM comparison) shows predicted class, confidence and probability distribution.
- [ ] Anomaly page shows score, status, contributing features and the disclaimer.
- [ ] Template-based report is generated for each analysis and downloadable.
- [ ] History, comparison of two signals, CSV/JSON export work.
- [ ] ML evaluation page shows real accuracy/precision/recall/F1, confusion matrix and accuracy-vs-SNR.
- [ ] No data leakage (disjoint recording IDs verified by test).
- [ ] All tests pass; `npm run build` passes; no console errors on any page.
- [ ] Limitations visible in README and UI.
- [ ] Data persists across restarts, and a backup restore has been tested.
- [ ] `PROGRESS.md` is fully up to date.

---

## 13. Session protocol

**At the start of every session**
1. Read `AGENT.md` and `PROGRESS.md`.
2. Run `git status`, backend tests, and confirm both servers start.
3. Resume at the "Next action" listed in `PROGRESS.md`.

**At the end of every session**
1. Run tests/lint/build.
2. Update `PROGRESS.md` (checkboxes, session log, decisions, blockers, next action).
3. Commit.

If a task takes more than ~2 failed attempts, stop, write down what you tried and the error in `PROGRESS.md`, and take the simplest alternative that satisfies the contract.