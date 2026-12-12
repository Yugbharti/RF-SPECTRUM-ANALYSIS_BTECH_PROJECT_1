"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { SpectrogramChart } from "@/components/charts/SpectrogramChart";
import { SpectrumChart } from "@/components/charts/SpectrumChart";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { ErrorState, Spinner } from "@/components/common/States";
import { fmtDate, fmtDb, fmtHz, fmtPercent } from "@/lib/formatters";
import {
  ApiError,
  getReport,
  getReportDownloadUrl,
  getSignal,
  getSpectrogram,
  getSpectrum,
} from "@/services/api";
import type {
  AnalysisReport,
  SignalMeta,
  SpectrogramResponse,
  SpectrumResponse,
} from "@/types/api";

function ReportDetailContent() {
  const params = useParams<{ id: string }>();
  const signalId = params.id;

  const [meta, setMeta] = useState<SignalMeta | null>(null);
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [spectrum, setSpectrum] = useState<SpectrumResponse | null>(null);
  const [spectrogram, setSpectrogram] = useState<SpectrogramResponse | null>(
    null,
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const c = new AbortController();
    Promise.all([
      getSignal(signalId, c.signal),
      getReport(signalId, c.signal),
      getSpectrum(signalId, undefined, undefined, c.signal),
      getSpectrogram(signalId, 256, 0.5, c.signal),
    ])
      .then(([m, r, sp, sg]) => {
        setMeta(m);
        setReport(r);
        setSpectrum(sp);
        setSpectrogram(sg);
        setError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Failed to load report. Run Analyze on this signal first.",
        );
      })
      .finally(() => setLoading(false));
    return () => c.abort();
  }, [signalId]);

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1F2735] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#E6EDF3]">
              Signal Intelligence Report
            </h1>
            {meta && report && (
              <p className="text-xs font-mono text-[#8B949E] mt-1">
                {meta.name} · Generated {fmtDate(report.created_at)}
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Link
              href={`/analyzer/${signalId}`}
              className="px-3 py-1.5 rounded border border-[#1F2735] text-xs text-[#E6EDF3] hover:border-[#2DD4BF]"
            >
              Back to Analyzer
            </Link>
            <a
              href={getReportDownloadUrl(signalId, "pdf")}
              className="px-3 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold hover:opacity-90"
            >
              Download PDF
            </a>
            <a
              href={getReportDownloadUrl(signalId, "md")}
              className="px-3 py-1.5 rounded border border-[#1F2735] text-xs text-[#E6EDF3] hover:border-[#2DD4BF]"
            >
              Download Markdown
            </a>
            <a
              href={getReportDownloadUrl(signalId, "json")}
              className="px-3 py-1.5 rounded border border-[#1F2735] text-xs text-[#E6EDF3] hover:border-[#2DD4BF]"
            >
              Download JSON
            </a>
          </div>
        </header>

        {loading ? (
          <Spinner label="Loading analysis report..." />
        ) : error ? (
          <ErrorState message={error} />
        ) : report ? (
          <>
            <Panel title="Executive Summary">
              <p className="text-sm text-[#E6EDF3] leading-relaxed">
                {report.summary_text}
              </p>
            </Panel>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Panel title="Findings & Interpretation">
                <ul className="space-y-2 text-xs text-[#E6EDF3]/90 list-disc pl-4">
                  {report.findings.map((f, idx) => (
                    <li key={idx} className="leading-relaxed">
                      {f}
                    </li>
                  ))}
                </ul>
              </Panel>

              <Panel title="Measured Metrics">
                <dl className="grid grid-cols-2 gap-3 font-mono text-xs">
                  <div>
                    <dt className="font-sans text-[#8B949E]">Predicted Class</dt>
                    <dd className="text-[#2DD4BF] font-semibold mt-0.5">
                      {report.classification.predicted} (
                      {fmtPercent(report.classification.confidence)})
                    </dd>
                  </div>
                  <div>
                    <dt className="font-sans text-[#8B949E]">Anomaly Score</dt>
                    <dd
                      className={`font-semibold mt-0.5 ${
                        report.anomaly.is_anomaly
                          ? "text-[#FB7185]"
                          : "text-[#2DD4BF]"
                      }`}
                    >
                      {report.anomaly.score.toFixed(4)} (
                      {report.anomaly.is_anomaly ? "FLAGGED" : "normal"})
                    </dd>
                  </div>
                  <div>
                    <dt className="font-sans text-[#8B949E]">Estimated SNR</dt>
                    <dd className="mt-0.5">{fmtDb(report.metrics.snr_db)}</dd>
                  </div>
                  <div>
                    <dt className="font-sans text-[#8B949E]">99% Bandwidth</dt>
                    <dd className="mt-0.5">
                      {fmtHz(report.metrics.bandwidth_99_hz)}
                    </dd>
                  </div>
                  <div>
                    <dt className="font-sans text-[#8B949E]">
                      Peak Frequency Offset
                    </dt>
                    <dd className="mt-0.5">
                      {fmtHz(report.metrics.peak_freq_hz)}
                    </dd>
                  </div>
                  <div>
                    <dt className="font-sans text-[#8B949E]">PAPR</dt>
                    <dd className="mt-0.5">{fmtDb(report.metrics.papr_db)}</dd>
                  </div>
                </dl>
              </Panel>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <SpectrumChart data={spectrum} />
              <SpectrogramChart data={spectrogram} />
            </div>
          </>
        ) : null}
      </div>
    </AppShell>
  );
}

export default function ReportDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-[#0B0E14] p-8">
          <Spinner label="Loading report..." />
        </div>
      }
    >
      <ReportDetailContent />
    </Suspense>
  );
}
