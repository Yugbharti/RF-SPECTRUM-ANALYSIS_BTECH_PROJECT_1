# API Contract — RF Spectrum Intelligence Platform

All backend endpoints return JSON (except file/CSV/Markdown downloads) and use HTTP status codes cleanly.
Validation and domain errors return:

```json
{
  "detail": "<human-readable message>",
  "code": "<machine_code>"
}
```

Base URL (local dev): `http://localhost:8000`

---

## 1. Shared Data Schemas

### `HealthResponse`
```json
{
  "status": "ok",
  "version": "0.1.0",
  "models_loaded": {
    "random_forest": false,
    "svm": false,
    "anomaly": false
  }
}
```

### `SignalMeta`
- `id`: `string` (UUID4)
- `name`: `string`
- `source`: `"upload" | "sample" | "generated"`
- `file_format`: `"npy" | "npz" | "csv" | "complex64" | null`
- `num_samples`: `integer`
- `sample_rate_hz`: `number` (> 0)
- `center_freq_hz`: `number | null`
- `duration_s`: `number`
- `created_at`: `string` (ISO 8601 datetime)
- `true_label`: `string | null` (only for samples/generated; never shown as a prediction)

### `GenerateRequest`
- `modulation`: `"AM" | "FM" | "BPSK" | "QPSK" | "8PSK" | "16QAM" | "Noise"`
- `snr_db`: `number` (`[-20, 40]`)
- `num_samples`: `integer` (`[1024, 1048576]`, default `8192`)
- `sample_rate_hz`: `number` (> 0, default `1000000`)
- `seed`: `integer | null` (default `null`)
- `extra`: `"none" | "cw_spur" | "burst" | "wideband_jammer"` (default `"none"`)

### `SignalMetrics`
- `snr_db`: `number | null`
- `snr_confidence`: `"high" | "medium" | "low"`
- `peak_freq_hz`: `number`
- `bandwidth_99_hz`: `number`
- `bandwidth_3db_hz`: `number`
- `signal_power_db`: `number`
- `mean_i`: `number`
- `mean_q`: `number`
- `var_i`: `number`
- `var_q`: `number`
- `spectral_entropy`: `number` (`[0, 1]`)
- `papr_db`: `number`

### `SpectrumResponse`
- `freq_hz`: `number[]` (<= 2048 points; baseband offsets or `+ center_freq_hz` if `absolute` is true)
- `magnitude_db`: `number[]`
- `psd_db`: `number[]`
- `absolute`: `boolean`

### `SpectrogramResponse`
- `time_s`: `number[]` (<= 400)
- `freq_hz`: `number[]` (<= 512)
- `power_db`: `number[][]` (shape `[len(time_s)][len(freq_hz)]`)

### `WaveformResponse`
- `time_s`: `number[]` (<= 5000, min/max-preserving decimation)
- `i`: `number[]`
- `q`: `number[]`
- `magnitude`: `number[]`

### `ConstellationResponse`
- `i`: `number[]` (<= 4000 points, after power normalisation)
- `q`: `number[]`

### `ClassProbability`
- `label`: `string`
- `probability`: `number`

### `ClassificationResult`
- `model`: `"random_forest" | "svm"`
- `predicted`: `string`
- `confidence`: `number`
- `probabilities`: `ClassProbability[]` (sorted descending, sums to ~1)
- `top_features`: `[string, number][]`
- `warnings`: `string[]`

### `AnomalyContributingFeature`
- `name`: `string`
- `value`: `number`
- `z_score`: `number`

### `AnomalyResult`
- `is_anomaly`: `boolean`
- `score`: `number` (`[0, 1]`, higher = more unusual)
- `threshold`: `number`
- `contributing_features`: `AnomalyContributingFeature[]` (top 3–5)
- `disclaimer`: `string` (fixed: `"An anomaly means the signal looks unusual compared with the training data. It does not indicate malicious activity."`)

### `AnalysisReport`
- `id`: `string` (UUID4)
- `signal_id`: `string`
- `created_at`: `string` (ISO 8601 datetime)
- `metrics`: `SignalMetrics`
- `classification`: `ClassificationResult`
- `anomaly`: `AnomalyResult`
- `summary_text`: `string`
- `findings`: `string[]`

---

## 2. Endpoints

| Method & Path | Request | Response | Notes |
|---|---|---|---|
| `GET /api/health` | — | `HealthResponse` | Service & model status |
| `POST /api/signals/upload` | multipart: `file`, `sample_rate_hz`, `center_freq_hz?`, `name?` | `SignalMeta` | Max 100 MB; `.npy`, `.npz`, `.csv`, `.complex64` |
| `POST /api/signals/generate` | `GenerateRequest` | `SignalMeta` | Deterministic if `seed` provided |
| `GET /api/samples` | — | `SampleInfo[]` | Lists built-in samples |
| `POST /api/samples/{name}/load` | — | `SignalMeta` | Registers sample as a signal |
| `GET /api/signals` | `?limit=50&offset=0` | `SignalListResponse` | Paginated signal list |
| `GET /api/signals/{id}` | — | `SignalMeta` | Signal metadata |
| `DELETE /api/signals/{id}` | — | `{ "deleted": true, "id": "..." }` | Cascades to analyses |
| `POST /api/signals/{id}/analyze` | — | `AnalysisReport` | Runs DSP + ML + Anomaly + Report and persists |
| `GET /api/signals/{id}/waveform` | `?start_s&end_s` | `WaveformResponse` | Bounded <= 5000 points |
| `GET /api/signals/{id}/spectrum` | `?f_min&f_max` | `SpectrumResponse` | Bounded <= 2048 points |
| `GET /api/signals/{id}/spectrogram` | `?nperseg=256&overlap=0.5` | `SpectrogramResponse` | Bounded <= 400 x 512 |
| `GET /api/signals/{id}/constellation` | — | `ConstellationResponse` | Bounded <= 4000 points |
| `POST /api/signals/{id}/classify` | `?model=random_forest\|svm` | `ClassificationResult` | 503 if model not trained |
| `POST /api/signals/{id}/detect-anomalies` | — | `AnomalyResult` | 503 if anomaly model not trained |
| `GET /api/signals/{id}/report` | `?format=json\|md` | `AnalysisReport` or Markdown text | Latest persisted report |
| `GET /api/history` | `?label&anomaly&start_date&end_date&limit=50&offset=0` | `HistoryResponse` | Paginated analyses |
| `GET /api/history/export` | `?format=csv\|json` | CSV or JSON download | Exact columns for CSV |
| `POST /api/compare` | `{ "signal_ids": [a, b] }` | `CompareResponse` | Side-by-side metrics + spectra |
| `GET /api/models/metrics` | — | `ModelEvaluationResponse` | Stored evaluation metrics |
| `GET /api/stats` | — | `DashboardStats` | Totals, class counts, recent activity |
