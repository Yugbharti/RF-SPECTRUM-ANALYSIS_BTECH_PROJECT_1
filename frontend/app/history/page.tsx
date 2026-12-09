"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { SpectrumChart } from "@/components/charts/SpectrumChart";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtDate, fmtDb, fmtHz, fmtPercent } from "@/lib/formatters";
import {
  ApiError,
  compareSignals,
  getHistory,
  getHistoryExportUrl,
} from "@/services/api";
import type { CompareResponse, HistoryItem } from "@/types/api";

const LABELS = ["", "AM", "FM", "BPSK", "QPSK", "8PSK", "16QAM", "Noise"];

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [labelFilter, setLabelFilter] = useState("");
  const [anomalyFilter, setAnomalyFilter] = useState<string>("");

  const [selectedSignalIds, setSelectedSignalIds] = useState<string[]>([]);
  const [comparing, setComparing] = useState(false);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);

  const fetchHistory = useCallback(
    (sig?: AbortSignal, showSpinner = true) => {
      if (showSpinner) {
        setLoading(true);
        setError(null);
      }
      const anomaly =
        anomalyFilter === ""
          ? undefined
          : anomalyFilter === "true"
            ? true
            : false;
      getHistory(
        {
          label: labelFilter || undefined,
          anomaly,
          limit: 100,
        },
        sig,
      )
        .then((res) => {
          setItems(res.items);
          setError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setError(
            err instanceof ApiError ? err.message : "Failed to load history.",
          );
        })
        .finally(() => setLoading(false));
    },
    [labelFilter, anomalyFilter],
  );

  useEffect(() => {
    const c = new AbortController();
    void Promise.resolve().then(() => fetchHistory(c.signal, false));
    return () => c.abort();
  }, [fetchHistory]);

  function toggleSelect(signalId: string) {
    setSelectedSignalIds((prev) => {
      if (prev.includes(signalId)) {
        return prev.filter((id) => id !== signalId);
      }
      if (prev.length >= 2) {
        return [prev[1], signalId];
      }
      return [...prev, signalId];
    });
  }

  async function handleCompare() {
    if (selectedSignalIds.length !== 2) return;
    setComparing(true);
    setCompareError(null);
    try {
      const res = await compareSignals([
        selectedSignalIds[0],
        selectedSignalIds[1],
      ]);
      setCompareData(res);
    } catch (err: unknown) {
      setCompareError(
        err instanceof ApiError ? err.message : "Comparison failed.",
      );
    } finally {
      setComparing(false);
    }
  }

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1F2735] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#E6EDF3]">
              Analysis History & Signal Comparison
            </h1>
            <p className="text-sm text-[#8B949E] mt-1">
              Filter past analyses, compare two signals side-by-side, or export
              results.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href={getHistoryExportUrl("csv")}
              className="px-3 py-1.5 rounded border border-[#1F2735] text-xs font-medium text-[#E6EDF3] hover:border-[#2DD4BF]"
            >
              Export CSV
            </a>
            <a
              href={getHistoryExportUrl("json")}
              className="px-3 py-1.5 rounded border border-[#1F2735] text-xs font-medium text-[#E6EDF3] hover:border-[#2DD4BF]"
            >
              Export JSON
            </a>
          </div>
        </header>

        <Panel
          title="Recorded Analyses"
          subtitle="Select any 2 signals to overlay their spectra and compare metrics"
          action={
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter by predicted class"
                value={labelFilter}
                onChange={(e) => setLabelFilter(e.target.value)}
                className="rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 text-xs text-[#E6EDF3]"
              >
                <option value="">All classes</option>
                {LABELS.filter(Boolean).map((lbl) => (
                  <option key={lbl} value={lbl}>
                    {lbl}
                  </option>
                ))}
              </select>
              <select
                aria-label="Filter by anomaly status"
                value={anomalyFilter}
                onChange={(e) => setAnomalyFilter(e.target.value)}
                className="rounded bg-[#0B0E14] border border-[#1F2735] px-2.5 py-1.5 text-xs text-[#E6EDF3]"
              >
                <option value="">All statuses</option>
                <option value="false">Normal only</option>
                <option value="true">Anomalies only</option>
              </select>
              <button
                type="button"
                disabled={selectedSignalIds.length !== 2 || comparing}
                onClick={handleCompare}
                className="px-3 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold disabled:opacity-40 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
              >
                {comparing
                  ? "Comparing..."
                  : `Compare (${selectedSignalIds.length}/2)`}
              </button>
            </div>
          }
        >
          {loading ? (
            <Spinner label="Loading analysis history..." />
          ) : error ? (
            <ErrorState message={error} onRetry={() => fetchHistory()} />
          ) : items.length === 0 ? (
            <EmptyState
              title="No analyses recorded"
              message="Open a signal in the Analyzer and click Analyze Signal to record results here."
              action={
                <Link
                  href="/analyzer"
                  className="inline-block px-3 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold"
                >
                  Open Analyzer
                </Link>
              }
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1F2735] text-[#8B949E]">
                    <th className="py-2 pr-3">Compare</th>
                    <th className="py-2 pr-4">Signal</th>
                    <th className="py-2 pr-4">Predicted</th>
                    <th className="py-2 pr-4">Confidence</th>
                    <th className="py-2 pr-4">SNR</th>
                    <th className="py-2 pr-4">99% BW</th>
                    <th className="py-2 pr-4">Anomaly</th>
                    <th className="py-2 pr-4">Date</th>
                    <th className="py-2">Links</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2735]/60">
                  {items.map((item) => {
                    const checked = selectedSignalIds.includes(item.signal_id);
                    return (
                      <tr key={item.analysis_id}>
                        <td className="py-2 pr-3">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleSelect(item.signal_id)}
                            aria-label={`Select ${item.signal_name} for comparison`}
                            className="accent-[#2DD4BF]"
                          />
                        </td>
                        <td className="py-2 pr-4 font-medium text-[#E6EDF3]">
                          {item.signal_name}
                        </td>
                        <td className="py-2 pr-4 font-mono text-[#2DD4BF]">
                          {item.predicted}
                        </td>
                        <td className="py-2 pr-4 font-mono">
                          {fmtPercent(item.confidence)}
                        </td>
                        <td className="py-2 pr-4 font-mono">
                          {fmtDb(item.snr_db)}
                        </td>
                        <td className="py-2 pr-4 font-mono">
                          {fmtHz(item.bandwidth_99_hz)}
                        </td>
                        <td className="py-2 pr-4 font-mono">
                          <span
                            className={
                              item.is_anomaly
                                ? "text-[#FB7185]"
                                : "text-[#8B949E]"
                            }
                          >
                            {item.is_anomaly ? "YES" : "No"} (
                            {item.anomaly_score.toFixed(2)})
                          </span>
                        </td>
                        <td className="py-2 pr-4 font-mono text-[#8B949E]">
                          {fmtDate(item.created_at)}
                        </td>
                        <td className="py-2 space-x-2 whitespace-nowrap">
                          <Link
                            href={`/analyzer/${item.signal_id}`}
                            className="text-[#2DD4BF] hover:underline"
                          >
                            Analyzer
                          </Link>
                          <Link
                            href={`/reports/${item.signal_id}`}
                            className="text-[#8B949E] hover:text-[#E6EDF3]"
                          >
                            Report
                          </Link>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        {compareError && <ErrorState message={compareError} />}

        {compareData && compareData.signals.length === 2 && (
          <div className="space-y-4">
            <SpectrumChart
              title={`Spectrum Overlay: ${compareData.signals[0].signal.name} vs ${compareData.signals[1].signal.name}`}
              data={compareData.signals[0].spectrum}
              overlay={{
                label: `${compareData.signals[1].signal.name} (PSD)`,
                data: compareData.signals[1].spectrum,
              }}
            />
            <Panel title="Side-by-Side Metrics">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead>
                    <tr className="border-b border-[#1F2735] text-[#8B949E] font-sans">
                      <th className="py-2 pr-4">Metric</th>
                      <th className="py-2 pr-4 text-[#2DD4BF]">
                        {compareData.signals[0].signal.name}
                      </th>
                      <th className="py-2 pr-4 text-[#F59E0B]">
                        {compareData.signals[1].signal.name}
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F2735]/60">
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        Sample Rate
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[0].signal.sample_rate_hz)}
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[1].signal.sample_rate_hz)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        Estimated SNR
                      </td>
                      <td className="py-2 pr-4">
                        {fmtDb(compareData.signals[0].metrics.snr_db)}
                      </td>
                      <td className="py-2 pr-4">
                        {fmtDb(compareData.signals[1].metrics.snr_db)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        99% Bandwidth
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[0].metrics.bandwidth_99_hz)}
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[1].metrics.bandwidth_99_hz)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        Peak Frequency
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[0].metrics.peak_freq_hz)}
                      </td>
                      <td className="py-2 pr-4">
                        {fmtHz(compareData.signals[1].metrics.peak_freq_hz)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        PAPR
                      </td>
                      <td className="py-2 pr-4">
                        {fmtDb(compareData.signals[0].metrics.papr_db)}
                      </td>
                      <td className="py-2 pr-4">
                        {fmtDb(compareData.signals[1].metrics.papr_db)}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 pr-4 font-sans text-[#8B949E]">
                        Spectral Entropy
                      </td>
                      <td className="py-2 pr-4">
                        {compareData.signals[0].metrics.spectral_entropy.toFixed(
                          4,
                        )}
                      </td>
                      <td className="py-2 pr-4">
                        {compareData.signals[1].metrics.spectral_entropy.toFixed(
                          4,
                        )}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </Panel>
          </div>
        )}
      </div>
    </AppShell>
  );
}
