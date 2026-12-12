export interface HealthResponse {
  status: "ok";
  version: string;
  database?: "ok" | "error";
  alembic_revision?: string | null;
  object_storage?: "ok" | "error" | "disabled";
  models_loaded: {
    random_forest: boolean;
    svm: boolean;
    anomaly: boolean;
  };
}

export type SignalSource = "upload" | "sample" | "generated";
export type FileFormat = "npy" | "npz" | "csv" | "complex64";
export type GeneratorProfile = "radioml_like" | "textbook";
export type ModelProfile =
  | "radioml"
  | "histgb"
  | "hybrid_histgb"
  | "legacy_synthetic";
export type ModulationType =
  | "AM"
  | "FM"
  | "BPSK"
  | "QPSK"
  | "8PSK"
  | "16QAM"
  | "Noise"
  | "AM-DSB"
  | "AM-SSB"
  | "CPFSK"
  | "GFSK"
  | "PAM4"
  | "QAM16"
  | "QAM64"
  | "WBFM";
export type AnomalyExtra = "none" | "cw_spur" | "burst" | "wideband_jammer";

export interface SignalMeta {
  id: string;
  name: string;
  source: SignalSource;
  file_format: string | null;
  num_samples: number;
  sample_rate_hz: number;
  center_freq_hz: number | null;
  duration_s: number;
  created_at: string;
  true_label: string | null;
}

export interface SignalListResponse {
  items: SignalMeta[];
  total: number;
  limit: number;
  offset: number;
}

export interface SampleInfo {
  name: string;
  filename: string;
  file_format: string;
  sample_rate_hz: number;
  center_freq_hz: number | null;
  num_samples: number;
  true_label: string;
  description: string;
}

export interface GenerateRequest {
  profile?: GeneratorProfile;
  modulation: string;
  snr_db: number;
  num_samples?: number;
  sample_rate_hz?: number;
  seed?: number | null;
  extra?: AnomalyExtra;
}

export interface SignalMetrics {
  snr_db: number | null;
  snr_confidence: "high" | "medium" | "low";
  peak_freq_hz: number;
  bandwidth_99_hz: number;
  bandwidth_3db_hz: number;
  signal_power_db: number;
  mean_i: number;
  mean_q: number;
  var_i: number;
  var_q: number;
  spectral_entropy: number;
  papr_db: number;
}

export interface SpectrumResponse {
  freq_hz: number[];
  magnitude_db: number[];
  psd_db: number[];
  absolute: boolean;
}

export interface SpectrogramResponse {
  time_s: number[];
  freq_hz: number[];
  power_db: number[][];
}

export interface WaveformResponse {
  time_s: number[];
  i: number[];
  q: number[];
  magnitude: number[];
}

export interface ConstellationResponse {
  i: number[];
  q: number[];
}

export interface ClassProbability {
  label: string;
  probability: number;
}

export interface ClassificationResult {
  model: string;
  predicted: string;
  confidence: number;
  probabilities: ClassProbability[];
  top_features: [string, number][];
  warnings: string[];
  window_count?: number | null;
  window_votes?: Record<string, number> | null;
  dataset_provenance?: string | null;
  family_predicted?: string | null;
  family_probabilities?: ClassProbability[] | null;
  is_uncertain?: boolean;
  abstain_threshold?: number | null;
  top_two?: ClassProbability[] | null;
}

export interface RadioMLDemoInfo {
  available: boolean;
  classes: string[];
  snrs: number[];
}

export interface RadioMLBatchResult {
  snr_db: number;
  count: number;
  profile: string;
  accuracy: number;
  family_accuracy: number;
  accepted_count: number;
  coverage: number;
  selective_accuracy: number;
  items: {
    true_label: string;
    predicted: string;
    family_predicted: string | null;
    confidence: number;
    is_uncertain: boolean;
    correct: boolean;
  }[];
}

export interface AnomalyContributingFeature {
  name: string;
  value: number;
  z_score: number;
}

export interface AnomalyResult {
  is_anomaly: boolean;
  score: number;
  threshold: number;
  contributing_features: AnomalyContributingFeature[];
  disclaimer: string;
}

export interface AnalysisReport {
  id: string;
  signal_id: string;
  created_at: string;
  metrics: SignalMetrics;
  classification: ClassificationResult;
  anomaly: AnomalyResult;
  summary_text: string;
  findings: string[];
  report_backend?: string;
}

export type FilterType = "none" | "lowpass" | "highpass" | "bandpass" | "notch";

export interface FilterParams {
  filterType?: FilterType;
  cutoffLowHz?: number;
  cutoffHighHz?: number;
  filterOrder?: number;
}

export type AnalyzerModelName =
  | "random_forest"
  | "svm"
  | "histgb"
  | "hybrid_histgb"
  | "cnn_1d"
  | "hybrid_fusion";

export interface HistoryItem {
  analysis_id: string;
  signal_id: string;
  signal_name: string;
  created_at: string;
  predicted: string;
  confidence: number;
  snr_db: number | null;
  bandwidth_99_hz: number;
  peak_freq_hz: number;
  is_anomaly: boolean;
  anomaly_score: number;
}

export interface HistoryResponse {
  items: HistoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface CompareRequest {
  signal_ids: [string, string];
}

export interface CompareSignalEntry {
  signal: SignalMeta;
  metrics: SignalMetrics;
  spectrum: SpectrumResponse;
}

export interface CompareResponse {
  signals: CompareSignalEntry[];
}

export interface MultiSignalEntry {
  signal: SignalMeta;
  metrics: SignalMetrics;
  classification: ClassificationResult;
  anomaly: AnomalyResult;
  spectrum: SpectrumResponse;
}

export interface MultiSignalAggregate {
  total_signals: number;
  anomaly_count: number;
  mean_snr_db: number | null;
  dominant_modulation: string;
  class_counts: Record<string, number>;
}

export interface MultiSignalResponse {
  entries: MultiSignalEntry[];
  aggregate: MultiSignalAggregate;
}

export interface DashboardStats {
  total_signals: number;
  total_analyses: number;
  anomaly_count: number;
  class_distribution: Record<string, number>;
  recent_activity: HistoryItem[];
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface SingleModelEval {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix_raw: number[][];
  confusion_matrix_normalized: number[][];
}

export interface SnrAccuracyPoint {
  snr_db: number;
  random_forest: number;
  svm: number;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
}

export interface AnomalyEvalMetrics {
  normal_test_count: number;
  false_positive_rate: number;
  samples_per_anomaly_type: number;
  detection_rates: Record<string, number>;
  held_out_novelty?: {
    held_out_classes: string[];
    known_test_count: number;
    novel_test_count: number;
    auroc: number;
    detection_rate_at_threshold: number;
  };
}

export interface ModelEvaluationResponse {
  generated_at: string;
  dataset?: {
    name: string;
    version: string;
    license: string;
    archive_sha256?: string;
    window_length?: number;
    citation?: string;
    leakage_note?: string;
  };
  classes: string[];
  dataset_size: number;
  split_sizes: {
    train: number;
    val: number;
    test: number;
  };
  models: {
    random_forest: SingleModelEval;
    svm: SingleModelEval;
  };
  accuracy_vs_snr: SnrAccuracyPoint[];
  feature_importances: FeatureImportanceItem[];
  anomaly?: AnomalyEvalMetrics;
}
