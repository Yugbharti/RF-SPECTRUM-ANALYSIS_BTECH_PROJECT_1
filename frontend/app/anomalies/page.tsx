"use client";

import { useEffect, useState } from "react";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtPercent } from "@/lib/formatters";
import {
  ApiError,
  detectAnomalies,
  getModelMetrics,
  listSignals,
} from "@/services/api";
import type {
  AnomalyResult,
  ModelEvaluationResponse,
  SignalMeta,
} from "@/types/api";

export default function AnomaliesPage() {
  const [signals, setSignals] = useState<SignalMeta[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [result, setResult] = useState<AnomalyResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [evalData, setEvalData] = useState<ModelEvaluationResponse | null>(
    null,
  );

  useEffect(() => {
    const c = new AbortController();
    listSignals(50, 0, c.signal)
      .then((res) => {
        setSignals(res.items);
        if (res.items.length > 0) setSelectedId(res.items[0].id);
      })
      .catch(() => {});
    getModelMetrics(c.signal)
      .then(setEvalData)
      .catch(() => {});
    return () => c.abort();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    const c = new AbortController();
    detectAnomalies(selectedId, c.signal)
      .then((res) => {
        setResult(res);
        setError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiError ? err.message : "Anomaly detection failed.",
        );
      })
      .finally(() => setLoading(false));
    return () => c.abort();
  }, [selectedId]);

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="border-b border-[#1F2735] pb-4">
          <h1 className="text-xl font-semibold text-[#E6EDF3]">
            Statistical Anomaly Detection
          </h1>
          <p className="text-sm text-[#8B949E] mt-1">
            Isolation Forest trained on in-distribution{" "}
            {evalData?.dataset?.name ?? "RadioML 2016.10A"} windows (SNR &gt;= 0
            dB) with heuristic z-score attribution.
          </p>
          {evalData?.anomaly?.held_out_novelty && (
            <p className="text-xs font-mono text-[#2DD4BF] mt-1.5">
              Held-out-class novelty AUROC:{" "}
              {evalData.anomaly.held_out_novelty.auroc.toFixed(4)} (held out:{" "}
              {evalData.anomaly.held_out_novelty.held_out_classes.join(", ")}) ·
              Synthetic injected anomalies evaluated separately
            </p>
          )}
        </header>

        <Panel
          title="Signal Anomaly Inspection"
          subtitle="Score normalized to [0, 1]; values >= threshold are flagged as unusual"
          action={
            <select
              aria-label="Select signal for anomaly detection"
              value={selectedId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-1.5 text-xs text-[#E6EDF3]"
            >
              {signals.length === 0 && <option value="">No signals</option>}
              {signals.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          }
        >
          {signals.length === 0 ? (
            <EmptyState
              title="No signals stored yet"
              message="Upload or generate a signal in the Analyzer to inspect anomaly scores."
            />
          ) : loading ? (
            <Spinner label="Evaluating anomaly score..." />
          ) : error ? (
            <ErrorState message={error} />
          ) : result ? (
            <div className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="p-4 rounded bg-[#0B0E14] border border-[#1F2735]">
                  <div className="text-xs text-[#8B949E]">Status</div>
                  <div
                    className={`text-lg font-mono font-semibold mt-1 ${
                      result.is_anomaly ? "text-[#FB7185]" : "text-[#2DD4BF]"
                    }`}
                  >
                    {result.is_anomaly ? "ANOMALY FLAGGED" : "NORMAL"}
                  </div>
                </div>
                <div className="p-4 rounded bg-[#0B0E14] border border-[#1F2735]">
                  <div className="text-xs text-[#8B949E]">Anomaly Score</div>
                  <div className="text-lg font-mono font-semibold text-[#E6EDF3] mt-1">
                    {result.score.toFixed(4)}
                  </div>
                </div>
                <div className="p-4 rounded bg-[#0B0E14] border border-[#1F2735]">
                  <div className="text-xs text-[#8B949E]">
                    Decision Threshold
                  </div>
                  <div className="text-lg font-mono font-semibold text-[#8B949E] mt-1">
                    {result.threshold.toFixed(4)}
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-medium uppercase tracking-wider text-[#8B949E]">
                  Top Contributing Features (Heuristic Z-Score)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#1F2735] text-[#8B949E]">
                        <th className="py-2 pr-4">Feature</th>
                        <th className="py-2 pr-4">Measured Value</th>
                        <th className="py-2 pr-4">Z-Score vs. Training Mean</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono divide-y divide-[#1F2735]/60">
                      {result.contributing_features.map((cf) => (
                        <tr key={cf.name}>
                          <td className="py-2 pr-4 text-[#E6EDF3]">
                            {cf.name}
                          </td>
                          <td className="py-2 pr-4">{cf.value.toFixed(4)}</td>
                          <td
                            className={`py-2 pr-4 ${
                              Math.abs(cf.z_score) >= 2.5
                                ? "text-[#FB7185]"
                                : "text-[#2DD4BF]"
                            }`}
                          >
                            {cf.z_score >= 0 ? "+" : ""}
                            {cf.z_score.toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <p className="text-xs text-[#F59E0B] border border-[#F59E0B]/30 bg-[#F59E0B]/5 rounded px-3 py-2">
                {result.disclaimer}
              </p>
            </div>
          ) : null}
        </Panel>

        {evalData?.anomaly && (
          <Panel
            title="Anomaly Detector Evaluation"
            subtitle="Measured on held-out normal test signals and fresh synthetic anomaly injections"
          >
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono">
              <div className="p-3 rounded bg-[#0B0E14] border border-[#1F2735]">
                <div className="text-xs font-sans text-[#8B949E]">
                  Normal Test FPR
                </div>
                <div className="text-base font-semibold text-[#2DD4BF] mt-1">
                  {fmtPercent(evalData.anomaly.false_positive_rate)}
                </div>
              </div>
              {Object.entries(evalData.anomaly.detection_rates).map(
                ([kind, rate]) => (
                  <div
                    key={kind}
                    className="p-3 rounded bg-[#0B0E14] border border-[#1F2735]"
                  >
                    <div className="text-xs font-sans text-[#8B949E]">
                      {kind} detection
                    </div>
                    <div className="text-base font-semibold text-[#E6EDF3] mt-1">
                      {fmtPercent(rate)}
                    </div>
                  </div>
                ),
              )}
            </div>
          </Panel>
        )}
      </div>
    </AppShell>
  );
}
