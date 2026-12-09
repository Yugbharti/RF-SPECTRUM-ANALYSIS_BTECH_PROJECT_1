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
      <div className="space-y-6">
        <header className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1F2735] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#E6EDF3]">
              RF Spectrum Intelligence Dashboard
            </h1>
            <p className="text-sm text-[#8B949E] mt-1">
              Overview of stored IQ captures, modulation classifications, and
              anomaly flags.
            </p>
          </div>
          <Link
            href="/analyzer"
            className="px-4 py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold hover:opacity-90 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
          >
            New Signal Analysis
          </Link>
        </header>

        {loading ? (
          <Spinner label="Loading workbench overview..." />
        ) : error ? (
          <ErrorState message={error} />
        ) : stats ? (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <Panel title="Signals Stored">
                <div className="text-2xl font-mono font-semibold text-[#E6EDF3]">
                  {stats.total_signals}
                </div>
              </Panel>
              <Panel title="Analyses Completed">
                <div className="text-2xl font-mono font-semibold text-[#2DD4BF]">
                  {stats.total_analyses}
                </div>
              </Panel>
              <Panel title="Anomalies Flagged">
                <div className="text-2xl font-mono font-semibold text-[#FB7185]">
                  {stats.anomaly_count}
                </div>
              </Panel>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <Panel
                title="Predicted Class Distribution"
                subtitle="Across all persisted analyses"
              >
                {classLabels.length === 0 ? (
                  <EmptyState
                    title="No classifications yet"
                    message="Generate or upload a signal and run Analyze to populate class distribution."
                  />
                ) : (
                  <Plot
                    data={[
                      {
                        x: classLabels,
                        y: classCounts,
                        type: "bar",
                        marker: { color: "#2DD4BF" },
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
                    message="Start in the Analyzer to inspect a sample or generate a synthetic signal."
                    action={
                      <Link
                        href="/analyzer"
                        className="inline-block px-3 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold"
                      >
                        Go to Analyzer
                      </Link>
                    }
                  />
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#1F2735] text-[#8B949E]">
                          <th className="py-2 pr-3">Signal</th>
                          <th className="py-2 pr-3">Class</th>
                          <th className="py-2 pr-3">Conf.</th>
                          <th className="py-2 pr-3">SNR</th>
                          <th className="py-2">When</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1F2735]/60">
                        {stats.recent_activity.map((item) => (
                          <tr key={item.analysis_id}>
                            <td className="py-2 pr-3">
                              <Link
                                href={`/analyzer/${item.signal_id}`}
                                className="text-[#E6EDF3] hover:text-[#2DD4BF]"
                              >
                                {item.signal_name}
                              </Link>
                            </td>
                            <td className="py-2 pr-3 font-mono text-[#2DD4BF]">
                              {item.predicted}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {fmtPercent(item.confidence)}
                            </td>
                            <td className="py-2 pr-3 font-mono">
                              {fmtDb(item.snr_db)}
                            </td>
                            <td className="py-2 font-mono text-[#8B949E]">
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
