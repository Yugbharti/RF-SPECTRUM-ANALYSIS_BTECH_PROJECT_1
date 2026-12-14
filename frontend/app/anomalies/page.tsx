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
        if (res.items.length > 0) {
          setLoading(true);
          setSelectedId(res.items[0].id);
        }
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
      <div className="space-y-5">
        <header className="border-b border-[var(--border-subtle)] pb-4">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            Statistical Anomaly Detection
          </h1>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            Isolation Forest trained on in-distribution{" "}
            {evalData?.dataset?.name ?? "RadioML 2016.10A"} windows (SNR &ge; 0
            dB) with heuristic z-score attribution.
          </p>
          {evalData?.anomaly?.held_out_novelty && (
            <p className="text-xs font-mono tabular-nums text-[var(--accent-signal)] mt-1.5">
              Held-out novelty AUROC:{" "}
              {evalData.anomaly.held_out_novelty.auroc.toFixed(4)} (held out:{" "}
              {evalData.anomaly.held_out_novelty.held_out_classes.join(", ")})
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
              onChange={(e) => {
                setLoading(true);
                setSelectedId(e.target.value);
              }}
              className="field-select"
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
              message="Upload or synthesize a signal in the Analyzer to inspect anomaly scores."
            />
          ) : loading ? (
            <Spinner label="Evaluating anomaly score..." />
          ) : error ? (
            <ErrorState message={error} />
          ) : result ? (
            <div className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[var(--border-subtle)] border border-[var(--border-subtle)] rounded-[var(--radius-sm)] bg-[var(--bg-inset)] font-mono tabular-nums">
                <div className="px-4 py-3">
                  <div className="text-[11px] font-sans text-[var(--text-muted)]">
                    Status
                  </div>
                  <div
                    className={`text-base font-semibold mt-1 ${
                      result.is_anomaly
                        ? "text-[#fb7185]"
                        : "text-[var(--accent-emerald)]"
                    }`}
                  >
                    {result.is_anomaly ? "ANOMALY FLAGGED" : "NORMAL"}
                  </div>
                </div>
                <div className="px-4 py-3">
                  <div className="text-[11px] font-sans text-[var(--text-muted)]">
                    Anomaly Score
                  </div>
                  <div className="text-base font-semibold text-[var(--text-primary)] mt-1">
                    {result.score.toFixed(4)}
                  </div>
                </div>
                <div className="px-4 py-3">
                  <div className="text-[11px] font-sans text-[var(--text-muted)]">
                    Decision Threshold
                  </div>
                  <div className="text-base font-semibold text-[var(--text-secondary)] mt-1">
                    {result.threshold.toFixed(4)}
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-medium text-[var(--text-secondary)]">
                  Top Contributing Features (Heuristic Z-Score)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs tabular-nums">
                    <thead>
                      <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                        <th className="py-2 pr-4 font-medium">Feature</th>
                        <th className="py-2 pr-4 font-medium">Measured Value</th>
                        <th className="py-2 pr-4 font-medium">
                          Z-Score vs. Training Mean
                        </th>
                      </tr>
                    </thead>
                    <tbody className="font-mono divide-y divide-[var(--border-subtle)]/70">
                      {result.contributing_features.map((cf) => (
                        <tr key={cf.name}>
                          <td className="py-2 pr-4 text-[var(--text-primary)]">
                            {cf.name}
                          </td>
                          <td className="py-2 pr-4">{cf.value.toFixed(4)}</td>
                          <td
                            className={`py-2 pr-4 ${
                              Math.abs(cf.z_score) >= 2.5
                                ? "text-[#fb7185]"
                                : "text-[var(--accent-signal)]"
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

              <p className="text-xs text-[var(--accent-amber)] border border-[var(--accent-amber)]/30 bg-[var(--accent-amber)]/5 rounded-[var(--radius-sm)] px-3 py-2">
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
            <div className="grid grid-cols-2 md:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-[var(--border-subtle)] border border-[var(--border-subtle)] rounded-[var(--radius-sm)] bg-[var(--bg-inset)] font-mono tabular-nums">
              <div className="px-4 py-3">
                <div className="text-[11px] font-sans text-[var(--text-muted)]">
                  Normal Test FPR
                </div>
                <div className="text-base font-semibold text-[var(--accent-signal)] mt-1">
                  {fmtPercent(evalData.anomaly.false_positive_rate)}
                </div>
              </div>
              {Object.entries(evalData.anomaly.detection_rates).map(
                ([kind, rate]) => (
                  <div key={kind} className="px-4 py-3">
                    <div className="text-[11px] font-sans text-[var(--text-muted)]">
                      {kind} detection
                    </div>
                    <div className="text-base font-semibold text-[var(--text-primary)] mt-1">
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
