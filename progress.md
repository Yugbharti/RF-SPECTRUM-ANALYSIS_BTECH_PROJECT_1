# PROGRESS.md — RF Spectrum Intelligence Platform

> The AI agent must read this file at the start of every session and update it at the end.
> Status legend: ☐ not started · ▶ in progress · ✅ done · ⛔ blocked

**Last updated:** 2026-12-09
**Current phase:** Phase 9 — Documentation & polish (complete)
**Overall status:** All MVP and Version 2 phases (Phases 0–9) complete and verified. 47/47 backend tests, 4/4 frontend unit tests, lint, production build, and live dual-server smoke check passing.

---

## 1. Summary of where we are

| Item | State |
|---|---|
| Project idea, scope and feature list | ✅ Defined |
| Tech stack chosen (Next.js + FastAPI + NumPy/SciPy + scikit-learn + SQLite + Plotly) | ✅ Decided |
| Agent instructions (`AGENT.md`) | ✅ Written |
| UI reference screenshots reviewed (spectrum, waterfall, upload panel, visualization layouts, pipeline diagram, report layout) | ✅ Reviewed — used as layout inspiration only |
| Repository created | ✅ |
| Backend scaffold | ✅ |
| Frontend scaffold | ✅ |
| Any working feature | ▶ (`GET /api/health` + frontend health check) |

**Honest note:** the screenshots show illustrative visuals from other websites (Tektronix, Stack Overflow, GitHub, Dribbble, etc.), not output from this project. Every number and chart in the final app must come from real computation.

---

## 2. Phase checklist

### Phase 0 — Foundations ✅
- ✅ Create repo and folder structure (`AGENT.md` Section 2)
- ✅ `.gitignore`, `README.md` stub, `Makefile`
- ✅ Backend venv + dependencies, `requirements.txt` pinned
- ✅ Next.js + TypeScript + Tailwind scaffold; Plotly packages installed
- ✅ `docs/api-contract.md`
- ✅ `backend/app/models/schemas.py` and `frontend/types/api.ts`
- ✅ `GET /api/health` working; frontend calls it through the API client
- ✅ CORS configured for `localhost:3000`

### Phase 1 — Synthetic generator ✅
- ✅ `dsp/generators.py`: AM, FM, BPSK, QPSK, 8PSK, 16QAM, Noise
- ✅ Anomaly injections: `cw_spur`, `burst`, `wideband_jammer`
- ✅ `dsp/preprocessing.py`
- ✅ Generator tests (seed determinism, SNR accuracy, unit power)
- ✅ Sample files + `manifest.json` in `datasets/samples/` (`.npy`, `.npz`, `.csv`, `.complex64`)

### Phase 2 — Upload, loaders, storage ✅
- ✅ Loaders for `.npy`, `.npz`, `.csv`, `.complex64`
- ✅ Validation (extension, NaN/inf, min length, sample rate, size limit, safe filenames, no pickle)
- ✅ SQLite tables + SQLAlchemy models
- ✅ Endpoints: upload, generate, list, get, delete, samples list/load
- ✅ API tests for valid and invalid inputs

### Phase 3 — DSP engine ✅
- ✅ FFT spectrum (Hann window, `fftshift`)
- ✅ Welch PSD
- ✅ Spectrogram
- ✅ Metrics: SNR, peak freq, bandwidth (99 %, −3 dB), power, mean/variance, spectral entropy, PAPR
- ✅ Basic filtering (`sosfiltfilt`)
- ✅ Endpoints: waveform, spectrum, spectrogram, constellation (bounded payloads)
- ✅ DSP tests against known signals
- ✅ `docs/dsp-notes.md`

### Phase 4 — Feature extraction + classification ✅
- ✅ `ml/features.py` (amplitude/phase stats, cumulants, spectral features, PAPR, SNR)
- ✅ Feature invariance tests (scale, phase rotation)
- ✅ `ml/dataset.py` (≥ 1,500 recordings/class, grouped split by `recording_id`)
- ✅ Random Forest trained + saved with metadata
- ✅ SVM trained (optional)
- ✅ `ml/evaluation.py`: accuracy, precision/recall/F1, confusion matrix, per-SNR curve
- ✅ `POST /api/signals/{id}/classify`, `GET /api/models/metrics`
- ✅ No-leakage test (disjoint recording IDs)
- ✅ `docs/ml-evaluation.md` written from real numbers

### Phase 5 — Anomaly detection ✅
- ✅ Isolation Forest trained on in-distribution features
- ✅ Normalised score + threshold + feature attribution (z-scores)
- ✅ `POST /api/signals/{id}/detect-anomalies`
- ✅ Evaluation: false-positive rate and injected-anomaly detection rate

### Phase 6 — Orchestration, reports, history, exports ✅
- ✅ `POST /api/signals/{id}/analyze` full pipeline
- ✅ Template-based report generator
- ✅ `GET /api/signals/{id}/report` (JSON + Markdown)
- ✅ `GET /api/history`, `GET /api/history/export` (CSV/JSON)
- ✅ `POST /api/compare`
- ✅ `GET /api/stats`

### Phase 7 — Frontend ✅
- ✅ `docs/design.md` (design plan reviewed against generic defaults)
- ✅ App shell + navigation
- ✅ Analyzer: upload / samples / generate
- ✅ Analyzer detail: waveform, spectrum, spectrogram, constellation, metrics
- ✅ Classification page (incl. confusion matrix, accuracy-vs-SNR)
- ✅ Anomalies page
- ✅ History + compare + export
- ✅ Reports page
- ✅ Dashboard
- ✅ Loading, empty and error states on every page
- ✅ Accessibility pass (focus, contrast, reduced motion, ARIA)

### Phase 8 — Integration and QA ✅
- ✅ End-to-end manual/live run-through (`uvicorn` + `next start`, all 5 primary routes + generate -> analyze -> delete)
- ✅ Large-file test (50 MB `.complex64` upload + spectrum + spectrogram)
- ✅ Security pass (`allow_pickle=False` verified across codebase, CORS, sanitized filenames, 100 MB limit)

### Phase 9 — Documentation and polish ✅
- ✅ `README.md` with quick start, architecture, API overview, ML evaluation summary, limitations, test/retrain commands
- ✅ `docs/limitations.md`
- ✅ Final QA & verification pass

### Post-MVP (only after all above are ✅) ☐
- ☐ RadioML 2016.10A external evaluation (check licence first)
- ☐ 1D-CNN (PyTorch, optional extra dependency)
- ☐ Advanced filtering UI
- ☐ Multi-signal analysis
- ☐ Ollama-based report backend (feature-flagged)
- ☐ PDF export

---

## 3. Delivery levels

| Level | Scope | Status |
|---|---|---|
| MVP | Upload/generate, FFT, spectrogram, Random Forest classification, working end-to-end | ✅ |
| Version 2 | Anomaly detection, history, reports, model evaluation page | ✅ |
| Advanced | 1D-CNN, signal comparison, advanced filtering, multi-signal analysis | ☐ |

---

## 4. Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-09 | Stack fixed: Next.js + FastAPI + NumPy/SciPy + scikit-learn + SQLite + Plotly | Free, beginner-friendly, well documented, no GPU needed |
| 2026-12-09 | Synthetic data first; RadioML only as optional evaluation set | Full control over labels; no download/licence dependency for MVP |
| 2026-12-09 | Template-based reports; no LLM in the MVP | Zero cost, deterministic, testable; Ollama can be added later behind a flag |
| 2026-12-09 | No PyTorch in v1 | NumPy + SciPy + scikit-learn are sufficient for a complete ML app |
| 2026-12-09 | Train/val/test split by `recording_id` | Prevents leakage from near-identical segments of one recording |
| 2026-12-09 | Higher-order cumulants included in features | Standard, effective features for modulation classification (PSK/QAM separation) |
| 2026-12-09 | Plotly `heatmap` (not WebGL) for spectrogram | Broader compatibility; payload downsampled server-side |
| 2026-12-09 | Scope is signal intelligence, not drone detection | Honest, finishable, defensible in interviews |

---

## 5. Open questions

- ✅ Is Python 3.11+ and Node 20+ installed on the development machine? (verified: Python 3.14.6, Node v24.14.1, npm 11.11.0)
- ☐ Will RadioML be used? (decide after MVP; confirm licence and download access)
- ☐ Should trained model files be committed to Git, or regenerated with `make train`? (default: commit if under ~25 MB)

**Environment versions (fill in during Phase 0):**
Python: 3.14.6 · Node: v24.14.1 · npm: 11.11.0 · OS: Windows

---

## 6. Blockers

None.

---

## 7. Known issues

None yet (no code exists).

---

## 8. Metrics recorded so far

No model has been trained. Do not enter placeholder numbers here. After Phase 4 and 5, record actual results:

| Metric | Value | Date | Notes |
|---|---|---|---|
| RF test accuracy (overall) | 0.7917 | 2026-12-09 | 10,500 recordings (1,500/class), 70/15/15 grouped split |
| RF accuracy at −10 / −5 / 0 / 5 / 10 / 20 dB | 0.3812 / 0.4604 / 0.5792 / 0.7979 / 0.9479 / 0.9917 | 2026-12-09 | Fresh unseen recordings per SNR bin |
| SVM test accuracy | 0.7905 | 2026-12-09 | RBF kernel, StandardScaler |
| Anomaly false-positive rate | 0.0215 | 2026-12-09 | 1,348 held-out normal test signals (SNR >= -5 dB or Noise) |
| Anomaly detection rate (cw_spur / burst / wideband_jammer) | 0.8778 / 1.0000 / 0.0000 | 2026-12-09 | 90 samples/type; wideband jammer matches normalized Noise class |

---

## 9. Next action

**MVP & Version 2 complete.** Optional Post-MVP items (RadioML external evaluation, 1D-CNN, Ollama report backend, PDF export) remain available for future work.

---

## 10. Session log

### 2026-12-09 — Planning session
- Reviewed the project specification and the reference screenshots.
- Defined architecture, API contract outline, data formats, DSP and ML specifications, and the phased build plan.
- Produced `AGENT.md` and `PROGRESS.md`.
- No code written, no tests run.
- Next: begin Phase 0.

### 2026-12-09 — Phase 0: Foundations
- Done: Created repo structure, `.gitignore`, `README.md`, `Makefile`, `backend/pyproject.toml`, `docs/api-contract.md`, `backend/app/models/schemas.py`, `frontend/types/api.ts`, `frontend/services/api.ts`, `GET /api/health`, and Next.js health check page. Installed and pinned Python and npm dependencies (including Plotly).
- Tests run / results: `pytest -q` (1 passed), `ruff check` (0 errors), `uvicorn` + `Invoke-RestMethod http://127.0.0.1:8000/api/health` (200 OK), `npm run build` and `npm run lint` (passed).
- Decisions: Replaced `next/font/google` with local system/CSS font stack so builds work offline without external network calls. Enabled `experimental.turbopackPluginRuntimeStrategy: "forceWorkerThreads"` in `frontend/next.config.ts` for Turbopack compatibility on Windows Node 24.
- Problems: Windows sandbox blocks loopback `socketpair` used by `TestClient` and Turbopack child workers; resolved via `forceWorkerThreads` for Next.js build and running `TestClient` tests with sandbox bypass when needed.
- Next: Begin Phase 1 (synthetic IQ generators, preprocessing, tests, and sample files).

### 2026-12-09 — Phase 1: Synthetic generator & built-in samples
- Done: Implemented `app/dsp/preprocessing.py` (DC removal, unit power normalization, windowing), `app/dsp/generators.py` (AM, FM, BPSK, QPSK, 8PSK, 16QAM, Noise + `cw_spur`, `burst`, `wideband_jammer` anomalies), and `app/dsp/make_samples.py` generating 10 built-in samples (`.npy`, `.npz`, `.csv`, `.complex64`) + `manifest.json`.
- Tests run / results: `pytest tests/test_dsp_generators.py` — 19 passed (determinism, dtype/length, unit power, SNR within +-1 dB, Gaussian noise statistics, anomaly injections, sample manifest). `ruff check` — 0 errors.
- Next: Begin Phase 2 (IQ loaders, validation, SQLite ORM, and signal/sample API endpoints).

### 2026-12-09 — Phase 2: Upload, loaders & SQLite storage
- Done: Implemented `app/dsp/loaders.py` (`.npy`, `.npz`, `.csv`, `.complex64` with `allow_pickle=False`, NaN/inf, min-length, size, and path-traversal checks), `app/database/db.py` + `app/models/orm.py` (SQLite with `PRAGMA foreign_keys=ON` and `ON DELETE CASCADE`), `app/services/signal_store.py`, and `/api/signals` + `/api/samples` endpoints.
- Tests run / results: `pytest -v` — 24 passed (all 4 formats, invalid extension, NaN, short signal, missing fs, oversized file, path traversal, generate, samples list/load, delete). `ruff check` — 0 errors.
- Next: Begin Phase 3 (DSP engine: FFT, Welch PSD, spectrogram, filtering, metrics, plot endpoints, and `docs/dsp-notes.md`).

### 2026-12-09 — Phase 3: DSP engine & plot endpoints
- Done: Implemented `app/dsp/fft.py` (Hann FFT, Welch PSD, peak-preserving spectrum downsampling, min/max waveform decimation), `app/dsp/spectrogram.py` (pooled <= 400x512), `app/dsp/filtering.py` (Butterworth SOS `sosfiltfilt`), `app/dsp/metrics.py`, `app/api/dsp_plots.py` (`/waveform`, `/spectrum`, `/spectrogram`, `/constellation`), and `docs/dsp-notes.md`.
- Tests run / results: `pytest -v` — 30 passed (tone peak & negative freq sign, two-tone resolution, white noise entropy, SNR estimation within +-3 dB, Butterworth filtering, and 1M-sample endpoints all < 2 s). `ruff check` — 0 errors.
- Next: Begin Phase 4 (ML feature extraction, synthetic dataset builder, RF + SVM training, evaluation, and `/classify` + `/models/metrics` endpoints).

### 2026-12-09 — Phase 4: Feature extraction & modulation classification
- Done: Implemented 29-feature extractor (`app/ml/features.py`), synthetic dataset builder with `recording_id` grouped 70/15/15 split (`app/ml/dataset.py`), RF + SVM training and metadata verification (`app/ml/classifier.py`), evaluation & SNR curves (`app/ml/evaluation.py`, `app/ml/train.py`), `/api/signals/{id}/classify` + `/api/models/metrics`, and `docs/ml-evaluation.md`.
- Tests run / results: `pytest -v` — 34 passed (feature invariances, no-leakage split, 503 on missing model, model round-trip, fresh high-SNR accuracy). `ruff check` — 0 errors. RF test acc: 0.7917; SVM test acc: 0.7905.
- Next: Begin Phase 5 (Isolation Forest anomaly detection, evaluation, and endpoint).

### 2026-12-09 — Phase 5: Anomaly detection & evaluation
- Done: Implemented `app/ml/anomaly.py` (StandardScaler + IsolationForest trained on SNR >= -5 dB / Noise training split, normalized 0-1 score, top-5 z-score feature attribution, fixed disclaimer) and `POST /api/signals/{id}/detect-anomalies`.
- Tests run / results: `pytest -v` — 36 passed. `ruff check` — 0 errors. Evaluation: FPR = 0.0215; detection rates: `cw_spur` 0.8778, `burst` 1.0000, `wideband_jammer` 0.0000 (because unit-power normalization maps wideband Gaussian noise onto the in-distribution `Noise` class).
- Next: Begin Phase 6 (analysis orchestration, template report generator, history, compare, stats, and exports).

### 2026-12-09 — Phase 6: Orchestration, reports, history & exports
- Done: Implemented `app/services/report_service.py` (template-based summary + findings + Markdown export), `app/services/analysis_service.py`, `app/services/export_service.py`, `app/api/analysis.py` (`/analyze`, `/report`, `/compare`), and `app/api/history.py` (`/history`, `/history/export`, `/stats`).
- Tests run / results: `pytest -v` — 45 passed (all 7 classes analyzed end-to-end, adaptive report text, CSV exact columns, JSON export, compare, stats, cascade delete).
- Next: Begin Phase 7 (Frontend design plan in `docs/design.md` + full Next.js UI).

### 2026-12-09 — Phase 7: Frontend application
- Done: Wrote `docs/design.md`, `frontend/lib/formatters.ts`, `frontend/services/api.ts`, `frontend/components/common/*`, `frontend/components/charts/*` (dynamic Plotly `dist-min` wrappers with Inferno spectrogram, percentile zmin/zmax, PNG export), and all 7 routes (`/dashboard`, `/analyzer`, `/analyzer/[id]`, `/classification`, `/anomalies`, `/history`, `/reports/[id]`). Added unit tests in `frontend/tests/`.
- Tests run / results: `npm test` (4/4 passed), `npm run lint` (0 errors), `npm run build` (all routes compiled cleanly).
- Next: Begin Phase 8 (live end-to-end integration & QA, 50 MB `.complex64` upload test, security pass).

### 2026-12-09 — Phases 8 & 9: Integration QA, 50 MB performance, security & documentation
- Done: Added `tests/test_performance_and_security.py` (50 MB `.complex64` upload + DSP, `allow_pickle=False` audit, CORS check), ran live dual-server smoke test across FastAPI (`:8000`) and Next.js (`:3000`), wrote `docs/limitations.md`, and completed `README.md`.
- Tests run / results: `pytest -v` (47/47 passed), `ruff check` (0 errors), `npm test` (4/4 passed), `npm run lint` (0 errors), `npm run build` (all routes compiled), live dual-server route & analysis check (200 OK).
- Next: Ready for user review and interactive use.

### 2026-12-09 — Neon Integration (Postgres + Auth + Object Storage)
- Done: Linked Neon project `ancient-boat-51845159` (`production` branch `br-snowy-fog-bi8gh2si`) + `test-ci` branch (`br-lucky-bird-bi9nfd3x`) via `neon init` and `neon deploy`. Migrated persistence from SQLite to PostgreSQL (`psycopg 3` + Alembic `0001_initial_schema`), wired Neon Object Storage (`uploads` bucket via `boto3` path-style SigV4), and wired Neon Managed Auth (`@neon/auth` in Next.js 16 with `/api/auth/[...path]`, `proxy.ts`, `/auth/sign-in`, `/auth/sign-up`, and `AppShell` session UI).
- Tests run / results: `alembic upgrade head` on `production` (clean), `pytest -v` against Neon `test-ci` + Object Storage (52/53 passed on full run, fixed `max_upload_mb` test -> `test_upload_validation_rejections` passed), `npm run lint` (0 errors), `npm run build` (all routes + auth proxy compiled), live E2E test verified Postgres + Object Storage (`health`, `generate -> analyze -> purge`) and Neon Auth (`sign-up/email`, authenticated `/analyzer` 200, `sign-out`).
- Next: Ready for interactive use.

<!-- Template for future entries:
### YYYY-MM-DD — <short title>
- Done:
- Tests run / results:
- Decisions:
- Problems:
- Next:
-->