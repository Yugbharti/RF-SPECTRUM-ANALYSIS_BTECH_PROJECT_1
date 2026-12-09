import type {
  AnalysisReport,
  AnomalyResult,
  ClassificationResult,
  CompareResponse,
  ConstellationResponse,
  DashboardStats,
  GenerateRequest,
  HealthResponse,
  HistoryResponse,
  ModelEvaluationResponse,
  SampleInfo,
  SignalListResponse,
  SignalMeta,
  SpectrogramResponse,
  SpectrumResponse,
  WaveformResponse,
} from "@/types/api";

export const API_BASE_URL = "/api/backend";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  const response = await fetch(url, {
    ...options,
    headers: {
      ...(options.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...options.headers,
    },
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    let code = "http_error";
    try {
      const payload = (await response.json()) as {
        detail?: string;
        code?: string;
      };
      if (payload.detail) detail = payload.detail;
      if (payload.code) code = payload.code;
    } catch {
      // keep default error message if body is not JSON
    }
    throw new ApiError(detail, response.status, code);
  }

  return (await response.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/api/health", { signal });
}

export function uploadSignal(
  file: File,
  sampleRateHz: number | null,
  centerFreqHz?: number | null,
  name?: string,
  signal?: AbortSignal,
): Promise<SignalMeta> {
  const form = new FormData();
  form.append("file", file);
  if (sampleRateHz !== null && !Number.isNaN(sampleRateHz)) {
    form.append("sample_rate_hz", String(sampleRateHz));
  }
  if (
    centerFreqHz !== undefined &&
    centerFreqHz !== null &&
    !Number.isNaN(centerFreqHz)
  ) {
    form.append("center_freq_hz", String(centerFreqHz));
  }
  if (name && name.trim()) {
    form.append("name", name.trim());
  }
  return request<SignalMeta>("/api/signals/upload", {
    method: "POST",
    body: form,
    signal,
  });
}

export function generateSignal(
  req: GenerateRequest,
  signal?: AbortSignal,
): Promise<SignalMeta> {
  return request<SignalMeta>("/api/signals/generate", {
    method: "POST",
    body: JSON.stringify(req),
    signal,
  });
}

export function listSamples(signal?: AbortSignal): Promise<SampleInfo[]> {
  return request<SampleInfo[]>("/api/samples", { signal });
}

export function loadSample(
  name: string,
  signal?: AbortSignal,
): Promise<SignalMeta> {
  return request<SignalMeta>(`/api/samples/${encodeURIComponent(name)}/load`, {
    method: "POST",
    signal,
  });
}

export function listSignals(
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<SignalListResponse> {
  return request<SignalListResponse>(
    `/api/signals?limit=${limit}&offset=${offset}`,
    { signal },
  );
}

export function getSignal(
  id: string,
  signal?: AbortSignal,
): Promise<SignalMeta> {
  return request<SignalMeta>(`/api/signals/${encodeURIComponent(id)}`, {
    signal,
  });
}

export function deleteSignal(
  id: string,
  signal?: AbortSignal,
): Promise<{ deleted: boolean; id: string }> {
  return request<{ deleted: boolean; id: string }>(
    `/api/signals/${encodeURIComponent(id)}`,
    { method: "DELETE", signal },
  );
}

export function getWaveform(
  id: string,
  startS?: number,
  endS?: number,
  signal?: AbortSignal,
): Promise<WaveformResponse> {
  const params = new URLSearchParams();
  if (startS !== undefined) params.set("start_s", String(startS));
  if (endS !== undefined) params.set("end_s", String(endS));
  const qs = params.toString() ? `?${params.toString()}` : "";
  return request<WaveformResponse>(
    `/api/signals/${encodeURIComponent(id)}/waveform${qs}`,
    { signal },
  );
}

export function getSpectrum(
  id: string,
  fMin?: number,
  fMax?: number,
  signal?: AbortSignal,
): Promise<SpectrumResponse> {
  const params = new URLSearchParams();
  if (fMin !== undefined) params.set("f_min", String(fMin));
  if (fMax !== undefined) params.set("f_max", String(fMax));
  const qs = params.toString() ? `?${params.toString()}` : "";
  return request<SpectrumResponse>(
    `/api/signals/${encodeURIComponent(id)}/spectrum${qs}`,
    { signal },
  );
}

export function getSpectrogram(
  id: string,
  nperseg = 256,
  overlap = 0.5,
  signal?: AbortSignal,
): Promise<SpectrogramResponse> {
  return request<SpectrogramResponse>(
    `/api/signals/${encodeURIComponent(id)}/spectrogram?nperseg=${nperseg}&overlap=${overlap}`,
    { signal },
  );
}

export function getConstellation(
  id: string,
  signal?: AbortSignal,
): Promise<ConstellationResponse> {
  return request<ConstellationResponse>(
    `/api/signals/${encodeURIComponent(id)}/constellation`,
    { signal },
  );
}

export function classifySignal(
  id: string,
  model: "random_forest" | "svm" = "random_forest",
  signal?: AbortSignal,
): Promise<ClassificationResult> {
  return request<ClassificationResult>(
    `/api/signals/${encodeURIComponent(id)}/classify?model=${model}`,
    { method: "POST", signal },
  );
}

export function detectAnomalies(
  id: string,
  signal?: AbortSignal,
): Promise<AnomalyResult> {
  return request<AnomalyResult>(
    `/api/signals/${encodeURIComponent(id)}/detect-anomalies`,
    { method: "POST", signal },
  );
}

export function analyzeSignal(
  id: string,
  model: "random_forest" | "svm" = "random_forest",
  signal?: AbortSignal,
): Promise<AnalysisReport> {
  return request<AnalysisReport>(
    `/api/signals/${encodeURIComponent(id)}/analyze?model=${model}`,
    { method: "POST", signal },
  );
}

export function getReport(
  id: string,
  signal?: AbortSignal,
): Promise<AnalysisReport> {
  return request<AnalysisReport>(
    `/api/signals/${encodeURIComponent(id)}/report?format=json`,
    { signal },
  );
}

export function getReportDownloadUrl(id: string, format: "json" | "md"): string {
  return `${API_BASE_URL}/api/signals/${encodeURIComponent(id)}/report?format=${format}`;
}

export function getHistory(
  filters: {
    label?: string;
    anomaly?: boolean;
    limit?: number;
    offset?: number;
  } = {},
  signal?: AbortSignal,
): Promise<HistoryResponse> {
  const params = new URLSearchParams();
  if (filters.label) params.set("label", filters.label);
  if (filters.anomaly !== undefined) params.set("anomaly", String(filters.anomaly));
  if (filters.limit !== undefined) params.set("limit", String(filters.limit));
  if (filters.offset !== undefined) params.set("offset", String(filters.offset));
  const qs = params.toString() ? `?${params.toString()}` : "";
  return request<HistoryResponse>(`/api/history${qs}`, { signal });
}

export function getHistoryExportUrl(format: "csv" | "json"): string {
  return `${API_BASE_URL}/api/history/export?format=${format}`;
}

export function compareSignals(
  signalIds: [string, string],
  signal?: AbortSignal,
): Promise<CompareResponse> {
  return request<CompareResponse>("/api/compare", {
    method: "POST",
    body: JSON.stringify({ signal_ids: signalIds }),
    signal,
  });
}

export function getModelMetrics(
  signal?: AbortSignal,
): Promise<ModelEvaluationResponse> {
  return request<ModelEvaluationResponse>("/api/models/metrics", { signal });
}

export function getDashboardStats(
  signal?: AbortSignal,
): Promise<DashboardStats> {
  return request<DashboardStats>("/api/stats", { signal });
}
