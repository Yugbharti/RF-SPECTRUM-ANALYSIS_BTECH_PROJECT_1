"use client";

import Link from "next/link";
import { Suspense, useEffect, useState } from "react";
import Plot, { BASE_LAYOUT, makePlotConfig } from "@/components/charts/PlotlyPlot";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtDb, fmtHz, fmtPercent } from "@/lib/formatters";
import { ApiError, listSignals, multiAnalyzeSignals } from "@/services/api";
import type {
  AnalyzerModelName,
  MultiSignalResponse,
  SignalMeta,
} from "@/types/api";

const TRACE_COLORS = [
  "#2DD4BF",
  "#38BDF8",
  "#F59E0B",
  "#A78BFA",
  "#FB7185",
  "#34D399",
];

function MultiSignalContent() {
  const [signals, setSignals] = useState<SignalMeta[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [model, setModel] = useState<AnalyzerModelName>("hybrid_histgb");
  const [loadingList, setLoadingList] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MultiSignalResponse | null>(null);

  useEffect(() => {
    const c = new AbortController();
    listSignals(50, 0, c.signal)
      .then((res) => {
        setSignals(res.items);
        if (res.items.length >= 2) {
          setSelectedIds([res.items[0].id, res.items[1].id]);
        }
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof ApiError ? err.message : "Failed to load signals.");
      })
      .finally(() => setLoadingList(false));
    return () => c.abort();
  }, []);

  const toggleId = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((item) => item !== id);
      if (prev.length >= 6) return prev;
      return [...prev, id];
    });
  };

  const handleRun = async () => {
    if (selectedIds.length < 2) {
      setError("Select at least 2 signals (up to 6) for multi-signal analysis.");
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const res = await multiAnalyzeSignals(selectedIds, model);
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof ApiError ? err.message : "Multi-signal analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const traces: Plotly.Data[] = (result?.entries ?? []).map((entry, idx) => ({
    x: entry.spectrum.freq_hz,
    y: entry.spectrum.psd_db,
    type: "scatter",
    mode: "lines",
    name: `${entry.signal.name} (${entry.classification.predicted})`,
    line: { color: TRACE_COLORS[idx % TRACE_COLORS.length], width: 1.75 },
  }));

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1F2735] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#E6EDF3]">
              Multi-Signal Analysis
            </h1>
            <p className="text-xs text-[#8B949E] mt-1">
              Overlay Welch PSD spectra and run simultaneous modulation &amp; anomaly profiling across 2–6 captures.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              aria-label="Select classifier model"
              value={model}
              onChange={(e) => setModel(e.target.value as AnalyzerModelName)}
              className="px-2.5 py-1.5 rounded bg-[#0B0E14] border border-[#1F2735] text-xs text-[#E6EDF3]"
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
              onClick={handleRun}
              disabled={running || selectedIds.length < 2}
              className="px-3.5 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold hover:opacity-90 disabled:opacity-50"
            >
              {running ? "Analyzing..." : `Analyze ${selectedIds.length} Signals`}
            </button>
          </div>
        </header>

        {error && <ErrorState message={error} />}

        <Panel title="Select Captures (2 to 6)">
          {loadingList ? (
            <Spinner label="Loading signal library..." />
          ) : signals.length < 2 ? (
            <EmptyState
              title="Need at least 2 signals"
              message="Upload or synthesize at least two signals in the Analyzer first."
            />
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
              {signals.map((sig) => {
                const checked = selectedIds.includes(sig.id);
                return (
                  <label
                    key={sig.id}
                    className={`flex items-center justify-between gap-2 p-2.5 rounded border text-xs cursor-pointer transition-colors ${
                      checked
                        ? "border-[#2DD4BF] bg-[#2DD4BF]/10 text-[#E6EDF3]"
                        : "border-[#1F2735] bg-[#0B0E14] text-[#8B949E] hover:border-[#334155]"
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleId(sig.id)}
                        className="accent-[#2DD4BF]"
                      />
                      <span className="truncate font-medium">{sig.name}</span>
                    </div>
                    <span className="font-mono text-[11px] shrink-0">
                      {sig.num_samples.toLocaleString()} pts
                    </span>
                  </label>
                );
              })}
            </div>
          )}
        </Panel>

        {running && <Spinner label="Running DSP & ML pipeline across selected signals..." />}

        {result && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <div className="p-3 rounded border border-[#1F2735] bg-[#121722]">
                <span className="text-[11px] text-[#8B949E]">Signals Analyzed</span>
                <p className="text-lg font-mono font-semibold text-[#E6EDF3]">
                  {result.aggregate.total_signals}
                </p>
              </div>
              <div className="p-3 rounded border border-[#1F2735] bg-[#121722]">
                <span className="text-[11px] text-[#8B949E]">Dominant Class</span>
                <p className="text-lg font-mono font-semibold text-[#2DD4BF]">
                  {result.aggregate.dominant_modulation}
                </p>
              </div>
              <div className="p-3 rounded border border-[#1F2735] bg-[#121722]">
                <span className="text-[11px] text-[#8B949E]">Mean Est. SNR</span>
                <p className="text-lg font-mono font-semibold text-[#E6EDF3]">
                  {result.aggregate.mean_snr_db !== null
                    ? fmtDb(result.aggregate.mean_snr_db)
                    : "N/A"}
                </p>
              </div>
              <div className="p-3 rounded border border-[#1F2735] bg-[#121722]">
                <span className="text-[11px] text-[#8B949E]">Anomalies Flagged</span>
                <p
                  className={`text-lg font-mono font-semibold ${
                    result.aggregate.anomaly_count > 0
                      ? "text-[#FB7185]"
                      : "text-[#34D399]"
                  }`}
                >
                  {result.aggregate.anomaly_count}
                </p>
              </div>
            </div>

            <Panel title="Overlaid Welch PSD Comparison">
              <div className="h-[340px] w-full">
                <Plot
                  data={traces}
                  layout={{
                    ...BASE_LAYOUT,
                    height: 330,
                    xaxis: { ...BASE_LAYOUT.xaxis, title: { text: "Frequency (Hz)" } },
                    yaxis: { ...BASE_LAYOUT.yaxis, title: { text: "PSD (dB/Hz)" } },
                    legend: { orientation: "h", y: -0.22 },
                  }}
                  config={makePlotConfig("multi-signal-psd")}
                  className="w-full h-full"
                />
              </div>
            </Panel>

            <Panel title="Comparative Telemetry Matrix">
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="border-b border-[#1F2735] text-[#8B949E]">
                    <tr>
                      <th className="py-2 pr-3">Signal</th>
                      <th className="py-2 pr-3">Prediction</th>
                      <th className="py-2 pr-3">Confidence</th>
                      <th className="py-2 pr-3">Est. SNR</th>
                      <th className="py-2 pr-3">99% OBW</th>
                      <th className="py-2 pr-3">PAPR</th>
                      <th className="py-2 pr-3">Anomaly</th>
                      <th className="py-2">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F2735]/60">
                    {result.entries.map((entry) => (
                      <tr key={entry.signal.id}>
                        <td className="py-2 pr-3 font-medium text-[#E6EDF3]">
                          {entry.signal.name}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[#2DD4BF]">
                          {entry.classification.predicted}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {fmtPercent(entry.classification.confidence)}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {entry.metrics.snr_db !== null
                            ? fmtDb(entry.metrics.snr_db)
                            : "N/A"}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {fmtHz(entry.metrics.bandwidth_99_hz)}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {fmtDb(entry.metrics.papr_db)}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          <span
                            className={
                              entry.anomaly.is_anomaly
                                ? "text-[#FB7185]"
                                : "text-[#34D399]"
                            }
                          >
                            {entry.anomaly.is_anomaly ? "FLAGGED" : "NORMAL"} (
                            {entry.anomaly.score.toFixed(2)})
                          </span>
                        </td>
                        <td className="py-2">
                          <Link
                            href={`/analyzer/${entry.signal.id}`}
                            className="text-[#38BDF8] hover:underline"
                          >
                            Open
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        )}
      </div>
    </AppShell>
  );
}

export default function MultiSignalPage() {
  return (
    <Suspense fallback={<Spinner label="Loading multi-signal workspace..." />}>
      <MultiSignalContent />
    </Suspense>
  );
}
