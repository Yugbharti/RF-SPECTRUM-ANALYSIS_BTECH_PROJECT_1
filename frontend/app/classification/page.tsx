"use client";

import { useEffect, useState } from "react";
import { ConfusionMatrixChart } from "@/components/charts/ConfusionMatrixChart";
import { SnrCurveChart } from "@/components/charts/SnrCurveChart";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtPercent } from "@/lib/formatters";
import {
  ApiError,
  classifySignal,
  getModelMetrics,
  listSignals,
} from "@/services/api";
import type {
  ClassificationResult,
  ModelEvaluationResponse,
  SignalMeta,
} from "@/types/api";

export default function ClassificationPage() {
  const [signals, setSignals] = useState<SignalMeta[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [rfResult, setRfResult] = useState<ClassificationResult | null>(null);
  const [svmResult, setSvmResult] = useState<ClassificationResult | null>(null);
  const [clfLoading, setClfLoading] = useState(false);
  const [clfError, setClfError] = useState<string | null>(null);

  const [evalData, setEvalData] = useState<ModelEvaluationResponse | null>(
    null,
  );
  const [evalLoading, setEvalLoading] = useState(true);
  const [evalError, setEvalError] = useState<string | null>(null);

  useEffect(() => {
    const c = new AbortController();
    listSignals(50, 0, c.signal)
      .then((res) => {
        setSignals(res.items);
        if (res.items.length > 0) setSelectedId(res.items[0].id);
      })
      .catch(() => {});

    getModelMetrics(c.signal)
      .then((m) => {
        setEvalData(m);
        setEvalError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setEvalError(
          err instanceof ApiError
            ? err.message
            : "Failed to load model evaluation metrics.",
        );
      })
      .finally(() => setEvalLoading(false));

    return () => c.abort();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    const c = new AbortController();
    Promise.all([
      classifySignal(selectedId, "random_forest", c.signal),
      classifySignal(selectedId, "svm", c.signal),
    ])
      .then(([rf, svm]) => {
        setRfResult(rf);
        setSvmResult(svm);
        setClfError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setClfError(
          err instanceof ApiError ? err.message : "Classification failed.",
        );
      })
      .finally(() => setClfLoading(false));
    return () => c.abort();
  }, [selectedId]);

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="border-b border-[#1F2735] pb-4">
          <h1 className="text-xl font-semibold text-[#E6EDF3]">
            Modulation Classification & Model Evaluation
          </h1>
          <p className="text-sm text-[#8B949E] mt-1">
            Compare Random Forest and RBF SVM predictions and inspect held-out
            test performance.
          </p>
        </header>

        <Panel
          title="Signal Classification Comparison"
          subtitle="Run RF and SVM side-by-side on any stored capture"
          action={
            <select
              aria-label="Select signal to classify"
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
              message="Upload or generate a signal in the Analyzer to classify it here."
            />
          ) : clfLoading ? (
            <Spinner label="Classifying signal with RF & SVM..." />
          ) : clfError ? (
            <ErrorState message={clfError} />
          ) : rfResult && svmResult ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {[
                { title: "Random Forest (Primary)", res: rfResult },
                { title: "SVM (RBF Kernel)", res: svmResult },
              ].map(({ title, res }) => (
                <div key={title} className="space-y-3">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs font-medium text-[#8B949E]">
                      {title}
                    </span>
                    <span className="font-mono text-base font-semibold text-[#2DD4BF]">
                      {res.predicted} ({fmtPercent(res.confidence)})
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {res.probabilities.map((p) => (
                      <div key={p.label} className="space-y-0.5">
                        <div className="flex justify-between text-xs font-mono">
                          <span className="text-[#E6EDF3]">{p.label}</span>
                          <span className="text-[#8B949E]">
                            {fmtPercent(p.probability)}
                          </span>
                        </div>
                        <div className="h-1.5 rounded bg-[#0B0E14] overflow-hidden">
                          <div
                            className="h-full bg-[#2DD4BF]"
                            style={{ width: `${Math.round(p.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                  {res.warnings.length > 0 && (
                    <div className="text-xs text-[#F59E0B] space-y-0.5 pt-1">
                      {res.warnings.map((w) => (
                        <p key={w}>Warning: {w}</p>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : null}
        </Panel>

        {evalLoading ? (
          <Spinner label="Loading stored model evaluation..." />
        ) : evalError ? (
          <ErrorState message={evalError} />
        ) : evalData ? (
          <>
            <Panel
              title="Held-out Test Split Metrics"
              subtitle={`Dataset: ${evalData.dataset_size.toLocaleString()} synthetic recordings (train ${evalData.split_sizes.train}, val ${evalData.split_sizes.val}, test ${evalData.split_sizes.test})`}
            >
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#1F2735] text-[#8B949E]">
                      <th className="py-2 pr-4">Class</th>
                      <th className="py-2 pr-4">RF Precision</th>
                      <th className="py-2 pr-4">RF Recall</th>
                      <th className="py-2 pr-4">RF F1</th>
                      <th className="py-2 pr-4">Support</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono divide-y divide-[#1F2735]/60">
                    {evalData.classes.map((cls) => {
                      const m = evalData.models.random_forest.per_class[cls];
                      return (
                        <tr key={cls}>
                          <td className="py-2 pr-4 font-sans font-medium text-[#E6EDF3]">
                            {cls}
                          </td>
                          <td className="py-2 pr-4">
                            {fmtPercent(m.precision)}
                          </td>
                          <td className="py-2 pr-4">{fmtPercent(m.recall)}</td>
                          <td className="py-2 pr-4 text-[#2DD4BF]">
                            {fmtPercent(m.f1)}
                          </td>
                          <td className="py-2 pr-4 text-[#8B949E]">
                            {m.support}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-4 pt-3 border-t border-[#1F2735] flex flex-wrap gap-6 font-mono text-xs">
                <span>
                  RF Accuracy:{" "}
                  <strong className="text-[#2DD4BF]">
                    {fmtPercent(evalData.models.random_forest.accuracy)}
                  </strong>
                </span>
                <span>
                  SVM Accuracy:{" "}
                  <strong className="text-[#F59E0B]">
                    {fmtPercent(evalData.models.svm.accuracy)}
                  </strong>
                </span>
              </div>
            </Panel>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <ConfusionMatrixChart
                classes={evalData.classes}
                matrix={
                  evalData.models.random_forest.confusion_matrix_normalized
                }
              />
              <SnrCurveChart data={evalData.accuracy_vs_snr} />
            </div>

            <Panel
              title="Top Random Forest Feature Importances"
              subtitle="Gini importance across the 29 extracted DSP & cumulant features"
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                {evalData.feature_importances.slice(0, 12).map((fi) => (
                  <div
                    key={fi.feature}
                    className="flex items-center justify-between px-3 py-2 rounded bg-[#0B0E14] border border-[#1F2735] text-xs font-mono"
                  >
                    <span className="text-[#E6EDF3] truncate pr-2">
                      {fi.feature}
                    </span>
                    <span className="text-[#2DD4BF]">
                      {(fi.importance * 100).toFixed(2)}%
                    </span>
                  </div>
                ))}
              </div>
            </Panel>
          </>
        ) : null}
      </div>
    </AppShell>
  );
}
