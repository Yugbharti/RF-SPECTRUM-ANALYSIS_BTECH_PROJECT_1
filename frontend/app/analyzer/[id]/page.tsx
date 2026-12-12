"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { ConstellationChart } from "@/components/charts/ConstellationChart";
import { SpectrogramChart } from "@/components/charts/SpectrogramChart";
import { SpectrumChart } from "@/components/charts/SpectrumChart";
import { WaveformChart } from "@/components/charts/WaveformChart";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { ErrorState, Spinner } from "@/components/common/States";
import { fmtDb, fmtDuration, fmtHz, fmtPercent } from "@/lib/formatters";
import {
  analyzeSignal,
  ApiError,
  getConstellation,
  getFilteredMetrics,
  getReport,
  getSignal,
  getSpectrogram,
  getSpectrum,
  getWaveform,
} from "@/services/api";
import type {
  AnalysisReport,
  AnalyzerModelName,
  ConstellationResponse,
  FilterParams,
  FilterType,
  SignalMeta,
  SignalMetrics,
  SpectrogramResponse,
  SpectrumResponse,
  WaveformResponse,
} from "@/types/api";

function AnalyzerDetailContent() {
  const params = useParams<{ id: string }>();
  const signalId = params.id;

  const [meta, setMeta] = useState<SignalMeta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);

  const [spectrum, setSpectrum] = useState<SpectrumResponse | null>(null);
  const [specLoading, setSpecLoading] = useState(true);
  const [specError, setSpecError] = useState<string | null>(null);

  const [nperseg, setNperseg] = useState(256);
  const [debouncedNperseg, setDebouncedNperseg] = useState(256);
  const [spectrogram, setSpectrogram] = useState<SpectrogramResponse | null>(
    null,
  );
  const [sgLoading, setSgLoading] = useState(true);
  const [sgError, setSgError] = useState<string | null>(null);

  const [waveform, setWaveform] = useState<WaveformResponse | null>(null);
  const [wfLoading, setWfLoading] = useState(true);
  const [wfError, setWfError] = useState<string | null>(null);

  const [constellation, setConstellation] =
    useState<ConstellationResponse | null>(null);
  const [constLoading, setConstLoading] = useState(true);
  const [constError, setConstError] = useState<string | null>(null);

  const [modelChoice, setModelChoice] = useState<AnalyzerModelName>("hybrid_histgb");
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  const [filterType, setFilterType] = useState<FilterType>("none");
  const [cutoffLowHz, setCutoffLowHz] = useState<number>(50000);
  const [cutoffHighHz, setCutoffHighHz] = useState<number>(250000);
  const [filterOrder, setFilterOrder] = useState<number>(4);
  const [appliedFilter, setAppliedFilter] = useState<FilterParams>({});
  const [filteredMetrics, setFilteredMetrics] = useState<SignalMetrics | null>(null);

  // Debounce nperseg slider (250ms)
  useEffect(() => {
    const timer = setTimeout(() => setDebouncedNperseg(nperseg), 250);
    return () => clearTimeout(timer);
  }, [nperseg]);

  // Load metadata + existing report if any
  useEffect(() => {
    const controller = new AbortController();
    getSignal(signalId, controller.signal)
      .then((res) => {
        setMeta(res);
        setMetaError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setMetaError(
          err instanceof Error ? err.message : "Failed to load signal.",
        );
      });

    getReport(signalId, controller.signal)
      .then((rep) => setReport(rep))
      .catch(() => {
        // No persisted report yet is expected before Analyze is clicked
      });

    return () => controller.abort();
  }, [signalId]);

  const loadSpectrum = useCallback(
    (sig?: AbortSignal, showSpinner = true) => {
      if (showSpinner) {
        setSpecLoading(true);
        setSpecError(null);
      }
      getSpectrum(signalId, undefined, undefined, sig, appliedFilter)
        .then((res) => {
          setSpectrum(res);
          setSpecError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setSpecError(err instanceof Error ? err.message : "Spectrum error");
        })
        .finally(() => setSpecLoading(false));
    },
    [signalId, appliedFilter],
  );

  const loadWaveform = useCallback(
    (sig?: AbortSignal, showSpinner = true) => {
      if (showSpinner) {
        setWfLoading(true);
        setWfError(null);
      }
      getWaveform(signalId, undefined, undefined, sig, appliedFilter)
        .then((res) => {
          setWaveform(res);
          setWfError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setWfError(err instanceof Error ? err.message : "Waveform error");
        })
        .finally(() => setWfLoading(false));
    },
    [signalId, appliedFilter],
  );

  const loadConstellation = useCallback(
    (sig?: AbortSignal, showSpinner = true) => {
      if (showSpinner) {
        setConstLoading(true);
        setConstError(null);
      }
      getConstellation(signalId, sig)
        .then((res) => {
          setConstellation(res);
          setConstError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setConstError(
            err instanceof Error ? err.message : "Constellation error",
          );
        })
        .finally(() => setConstLoading(false));
    },
    [signalId],
  );

  useEffect(() => {
    const c = new AbortController();
    void Promise.resolve().then(() => {
      loadSpectrum(c.signal, false);
      loadWaveform(c.signal, false);
      loadConstellation(c.signal, false);
    });
    return () => c.abort();
  }, [loadSpectrum, loadWaveform, loadConstellation]);

  useEffect(() => {
    const c = new AbortController();
    getSpectrogram(signalId, debouncedNperseg, 0.5, c.signal, appliedFilter)
      .then((res) => {
        setSpectrogram(res);
        setSgError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setSgError(err instanceof Error ? err.message : "Spectrogram error");
      })
      .finally(() => setSgLoading(false));
    return () => c.abort();
  }, [signalId, debouncedNperseg, appliedFilter]);

  useEffect(() => {
    if (!appliedFilter.filterType || appliedFilter.filterType === "none") {
      return;
    }
    const c = new AbortController();
    getFilteredMetrics(signalId, appliedFilter, c.signal)
      .then((res) => setFilteredMetrics(res))
      .catch(() => {});
    return () => c.abort();
  }, [signalId, appliedFilter]);

  function handleApplyFilter() {
    if (filterType === "none") {
      setAppliedFilter({});
      setFilteredMetrics(null);
      return;
    }
    setAppliedFilter({
      filterType,
      cutoffLowHz,
      cutoffHighHz,
      filterOrder,
    });
  }

  function handleResetFilter() {
    setFilterType("none");
    setAppliedFilter({});
    setFilteredMetrics(null);
  }

  async function handleAnalyze() {
    setAnalyzing(true);
    setAnalyzeError(null);
    try {
      const res = await analyzeSignal(signalId, modelChoice);
      setReport(res);
    } catch (err: unknown) {
      setAnalyzeError(
        err instanceof ApiError ? err.message : "Analysis failed.",
      );
    } finally {
      setAnalyzing(false);
    }
  }

  return (
    <AppShell>
      <div className="space-y-6">
        {metaError ? (
          <ErrorState message={metaError} />
        ) : !meta ? (
          <Spinner label="Loading signal workbench..." />
        ) : (
          <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1F2735] pb-4">
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-xl font-semibold text-[#E6EDF3]">
                  {meta.name}
                </h1>
                <span className="px-2 py-0.5 text-[11px] font-mono uppercase rounded bg-[#1F2735] text-[#2DD4BF]">
                  {meta.source}
                </span>
                {meta.true_label && (
                  <span className="px-2 py-0.5 text-[11px] font-mono rounded border border-[#1F2735] text-[#8B949E]">
                    Ground truth: {meta.true_label}
                  </span>
                )}
              </div>
              <p className="text-xs font-mono text-[#8B949E] mt-1">
                {meta.num_samples.toLocaleString()} samples · fs{" "}
                {fmtHz(meta.sample_rate_hz)} · duration{" "}
                {fmtDuration(meta.duration_s)}
                {meta.center_freq_hz !== null
                  ? ` · fc ${fmtHz(meta.center_freq_hz)}`
                  : " · baseband"}
              </p>
            </div>

            <div className="flex items-center gap-2">
              <select
                aria-label="Classifier model"
                value={modelChoice}
                onChange={(e) =>
                  setModelChoice(e.target.value as AnalyzerModelName)
                }
                className="rounded bg-[#121722] border border-[#1F2735] px-2.5 py-2 text-xs text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
              >
                <option value="hybrid_histgb">Hybrid HistGB (51-feat)</option>
                <option value="histgb">HistGB (51-feat)</option>
                <option value="hybrid_fusion">Hybrid Fusion (HistGB + 1D-CNN)</option>
                <option value="cnn_1d">1D-CNN (Raw IQ)</option>
                <option value="random_forest">Random Forest</option>
                <option value="svm">SVM (RBF)</option>
              </select>
              <button
                type="button"
                onClick={handleAnalyze}
                disabled={analyzing}
                className="px-4 py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold hover:opacity-90 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
              >
                {analyzing ? "Analyzing..." : "Analyze Signal"}
              </button>
              {report && (
                <Link
                  href={`/reports/${signalId}`}
                  className="px-3 py-2 rounded border border-[#1F2735] text-xs font-medium text-[#E6EDF3] hover:border-[#2DD4BF] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  View Report
                </Link>
              )}
            </div>
          </header>
        )}

        {analyzeError && <ErrorState message={analyzeError} />}

        <Panel title="Advanced DSP Filter (Zero-Phase Butterworth / Notch)">
          <div className="flex flex-wrap items-end gap-3 text-xs">
            <div>
              <label className="block text-[#8B949E] mb-1">Filter Type</label>
              <select
                aria-label="Filter type"
                value={filterType}
                onChange={(e) => setFilterType(e.target.value as FilterType)}
                className="rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 text-[#E6EDF3]"
              >
                <option value="none">None (Bypass)</option>
                <option value="lowpass">Lowpass</option>
                <option value="highpass">Highpass</option>
                <option value="bandpass">Bandpass</option>
                <option value="notch">Notch (CW Spur)</option>
              </select>
            </div>

            {(filterType === "highpass" || filterType === "bandpass" || filterType === "notch") && (
              <div>
                <label className="block text-[#8B949E] mb-1">
                  {filterType === "notch" ? "Notch Freq (Hz)" : "Low Cutoff (Hz)"}
                </label>
                <input
                  type="number"
                  min={100}
                  step={1000}
                  value={cutoffLowHz}
                  onChange={(e) => setCutoffLowHz(Number(e.target.value))}
                  className="w-32 rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 font-mono text-[#E6EDF3]"
                />
              </div>
            )}

            {(filterType === "lowpass" || filterType === "bandpass") && (
              <div>
                <label className="block text-[#8B949E] mb-1">High Cutoff (Hz)</label>
                <input
                  type="number"
                  min={100}
                  step={1000}
                  value={cutoffHighHz}
                  onChange={(e) => setCutoffHighHz(Number(e.target.value))}
                  className="w-32 rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 font-mono text-[#E6EDF3]"
                />
              </div>
            )}

            {filterType !== "none" && (
              <div>
                <label className="block text-[#8B949E] mb-1">Order</label>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={filterOrder}
                  onChange={(e) => setFilterOrder(Number(e.target.value))}
                  className="w-20 rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 font-mono text-[#E6EDF3]"
                />
              </div>
            )}

            <button
              type="button"
              onClick={handleApplyFilter}
              className="px-3 py-1.5 rounded bg-[#38BDF8] text-[#0B0E14] font-semibold hover:opacity-90"
            >
              Apply Filter
            </button>
            {appliedFilter.filterType && appliedFilter.filterType !== "none" && (
              <button
                type="button"
                onClick={handleResetFilter}
                className="px-3 py-1.5 rounded border border-[#1F2735] text-[#E6EDF3] hover:border-[#FB7185]"
              >
                Reset
              </button>
            )}
          </div>
          {filteredMetrics && (
            <div className="mt-3 pt-3 border-t border-[#1F2735] flex flex-wrap gap-4 text-xs font-mono text-[#2DD4BF]">
              <span>
                Filtered SNR:{" "}
                {filteredMetrics.snr_db !== null ? fmtDb(filteredMetrics.snr_db) : "N/A"}
              </span>
              <span>Filtered 99% BW: {fmtHz(filteredMetrics.bandwidth_99_hz)}</span>
              <span>Filtered PAPR: {fmtDb(filteredMetrics.papr_db)}</span>
            </div>
          )}
        </Panel>

        {report && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <Panel title="Classification & Anomaly" className="lg:col-span-1">
              <div className="space-y-3 text-sm">
                <div className="flex items-baseline justify-between">
                  <span className="text-[#8B949E] text-xs">Predicted</span>
                  <span className="font-mono text-lg font-semibold text-[#2DD4BF]">
                    {report.classification.predicted} (
                    {fmtPercent(report.classification.confidence)})
                  </span>
                </div>
                <div className="flex items-baseline justify-between">
                  <span className="text-[#8B949E] text-xs">Anomaly Status</span>
                  <span
                    className={`font-mono text-xs font-semibold ${
                      report.anomaly.is_anomaly
                        ? "text-[#FB7185]"
                        : "text-[#2DD4BF]"
                    }`}
                  >
                    {report.anomaly.is_anomaly ? "UNUSUAL" : "NORMAL"} (score{" "}
                    {report.anomaly.score.toFixed(3)})
                  </span>
                </div>
                <p className="text-xs text-[#E6EDF3]/90 leading-relaxed pt-1 border-t border-[#1F2735]">
                  {report.summary_text}
                </p>
              </div>
            </Panel>

            <Panel title="Signal Quality Metrics" className="lg:col-span-2">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
                {[
                  {
                    label: "Est. SNR",
                    value: fmtDb(report.metrics.snr_db),
                    sub: `conf: ${report.metrics.snr_confidence}`,
                  },
                  {
                    label: "Peak Offset",
                    value: fmtHz(report.metrics.peak_freq_hz),
                  },
                  {
                    label: "99% Bandwidth",
                    value: fmtHz(report.metrics.bandwidth_99_hz),
                  },
                  {
                    label: "-3 dB BW",
                    value: fmtHz(report.metrics.bandwidth_3db_hz),
                  },
                  {
                    label: "Rel. Power",
                    value: fmtDb(report.metrics.signal_power_db),
                  },
                  {
                    label: "PAPR",
                    value: fmtDb(report.metrics.papr_db),
                  },
                  {
                    label: "Spec. Entropy",
                    value: report.metrics.spectral_entropy.toFixed(3),
                  },
                  {
                    label: "Var(I) / Var(Q)",
                    value: `${report.metrics.var_i.toFixed(2)} / ${report.metrics.var_q.toFixed(2)}`,
                  },
                ].map((m) => (
                  <div
                    key={m.label}
                    className="p-2.5 rounded bg-[#0B0E14] border border-[#1F2735]"
                  >
                    <div className="text-[11px] font-sans text-[#8B949E]">
                      {m.label}
                    </div>
                    <div className="text-sm font-semibold text-[#E6EDF3] mt-0.5">
                      {m.value}
                    </div>
                    {m.sub && (
                      <div className="text-[10px] text-[#8B949E]">
                        {m.sub}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Panel>
          </div>
        )}

        {/* Hero Spectrum + Spectrogram Pair */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SpectrumChart
            data={spectrum}
            loading={specLoading}
            error={specError}
            onRetry={() => loadSpectrum()}
          />
          <SpectrogramChart
            data={spectrogram}
            loading={sgLoading}
            error={sgError}
            action={
              <label className="flex items-center gap-2 text-xs text-[#8B949E]">
                <span>FFT size</span>
                <select
                  value={nperseg}
                  onChange={(e) => setNperseg(Number(e.target.value))}
                  aria-label="Spectrogram FFT size"
                  className="rounded bg-[#0B0E14] border border-[#1F2735] px-2 py-1 font-mono text-xs text-[#E6EDF3]"
                >
                  {[64, 128, 256, 512, 1024].map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
            }
          />
        </div>

        {/* Secondary Waveform + Constellation Pair */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <WaveformChart
            data={waveform}
            loading={wfLoading}
            error={wfError}
            onRetry={() => loadWaveform()}
          />
          <ConstellationChart
            data={constellation}
            loading={constLoading}
            error={constError}
            onRetry={() => loadConstellation()}
          />
        </div>
      </div>
    </AppShell>
  );
}

export default function AnalyzerDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-[#0B0E14] p-8">
          <Spinner label="Loading signal workbench..." />
        </div>
      }
    >
      <AnalyzerDetailContent />
    </Suspense>
  );
}
