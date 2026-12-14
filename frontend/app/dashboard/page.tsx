"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import Plot, { BASE_LAYOUT, makePlotConfig } from "@/components/charts/PlotlyPlot";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtDate, fmtDb, fmtPercent } from "@/lib/formatters";
import { ApiError, getDashboardStats } from "@/services/api";
import type { DashboardStats } from "@/types/api";

export default function DashboardPage() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const c = new AbortController();
    getDashboardStats(c.signal)
      .then((res) => {
        setStats(res);
        setError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Unable to load dashboard stats.",
        );
      })
      .finally(() => setLoading(false));
    return () => c.abort();
  }, []);

  const classLabels = stats ? Object.keys(stats.class_distribution) : [];
  const classCounts = stats ? Object.values(stats.class_distribution) : [];

  return (
    <AppShell>
      <div className="space-y-5">
        <header className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--border-subtle)] pb-4">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Spectrum Workbench
            </h1>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              Persisted IQ captures, modulation classifications, and anomaly flags.
            </p>
          </div>
          <Link href="/analyzer" className="btn-primary">
            New Signal Analysis
          </Link>
        </header>

        {loading ? (
          <Spinner label="Loading workbench overview..." />
        ) : error ? (
          <ErrorState message={error} />
        ) : stats ? (
          <>
            <div
              aria-label="Workbench summary"
              className="readout-strip grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-subtle)]"
            >
              <div className="px-4 py-3">
                <div className="text-[11px] text-[var(--text-muted)]">
                  Signals Stored
                </div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-[var(--text-primary)] mt-1">
                  {stats.total_signals}
                </div>
              </div>
              <div className="px-4 py-3">
                <div className="text-[11px] text-[var(--text-muted)]">
                  Analyses Completed
                </div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-[var(--accent-signal)] mt-1">
                  {stats.total_analyses}
                </div>
              </div>
              <div className="px-4 py-3">
                <div className="text-[11px] text-[var(--text-muted)]">
                  Anomalies Flagged
                </div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-[#fb7185] mt-1">
                  {stats.anomaly_count}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <Panel
                title="Predicted Class Distribution"
                subtitle="Across all persisted analyses"
              >
                {classLabels.length === 0 ? (
                  <EmptyState
                    title="No classifications recorded"
                    message="Upload or synthesize an IQ capture and run Analyze to populate class counts."
                  />
                ) : (
                  <Plot
                    data={[
                      {
                        x: classLabels,
                        y: classCounts,
                        type: "bar",
                        marker: { color: "#2dd4bf" },
                      },
                    ]}
                    layout={{
                      ...BASE_LAYOUT,
                      height: 280,
                      xaxis: { ...BASE_LAYOUT.xaxis, title: { text: "Class" } },
                      yaxis: { ...BASE_LAYOUT.yaxis, title: { text: "Count" } },
                    }}
                    config={makePlotConfig("rf_class_distribution")}
                    useResizeHandler
                    className="w-full"
                  />
                )}
              </Panel>

              <Panel
                title="Recent Activity"
                subtitle="Latest analyzed IQ captures"
              >
                {stats.recent_activity.length === 0 ? (
                  <EmptyState
                    title="No recent analyses"
                    message="Open the Analyzer to inspect a sample or synthesize a test waveform."
                    action={
                      <Link href="/analyzer" className="btn-primary">
                        Open Analyzer
                      </Link>
                    }
                  />
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs tabular-nums">
                      <thead>
                        <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                          <th className="py-2 pr-3 font-medium">Signal</th>
                          <th className="py-2 pr-3 font-medium">Class</th>
                          <th className="py-2 pr-3 font-medium">Conf.</th>
                          <th className="py-2 pr-3 font-medium">SNR</th>
                          <th className="py-2 font-medium">Timestamp</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border-subtle)]/70">
                        {stats.recent_activity.map((item) => (
                          <tr
                            key={item.analysis_id}
                            className="hover:bg-[var(--bg-elevated)]/40 transition-colors"
                          >
                            <td className="py-2 pr-3">
                              <Link
                                href={`/analyzer/${item.signal_id}`}
                                className="text-[var(--text-primary)] hover:text-[var(--accent-signal)]"
                              >
                                {item.signal_name}
                              </Link>
                            </td>
                            <td className="py-2 pr-3 font-mono text-[var(--accent-signal)]">
                              {item.predicted}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {fmtPercent(item.confidence)}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {fmtDb(item.snr_db)}
                            </td>
                            <td className="py-2 font-mono text-[var(--text-muted)]">
                              {fmtDate(item.created_at)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Panel>
            </div>
          </>
        ) : null}
      </div>
    </AppShell>
  );
}
