"use client";

import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";
import type { SnrAccuracyPoint } from "@/types/api";

interface SnrCurveChartProps {
  data: SnrAccuracyPoint[] | null;
  loading?: boolean;
  error?: string | null;
}

export function SnrCurveChart({
  data,
  loading = false,
  error = null,
}: SnrCurveChartProps) {
  return (
    <ChartFrame
      title="Accuracy vs. SNR"
      subtitle="Fresh unseen synthetic recordings per SNR bin"
      loading={loading}
      error={error}
      ariaLabel="Classification accuracy versus SNR line chart"
    >
      <Plot
        data={
          data
            ? [
                {
                  x: data.map((d) => d.snr_db),
                  y: data.map((d) => d.random_forest * 100),
                  type: "scatter",
                  mode: "lines+markers",
                  name: "Random Forest",
                  line: { color: "#2DD4BF", width: 2 },
                },
                {
                  x: data.map((d) => d.snr_db),
                  y: data.map((d) => d.svm * 100),
                  type: "scatter",
                  mode: "lines+markers",
                  name: "SVM (RBF)",
                  line: { color: "#F59E0B", width: 2, dash: "dash" },
                },
              ]
            : []
        }
        layout={{
          ...BASE_LAYOUT,
          height: 360,
          xaxis: { ...BASE_LAYOUT.xaxis, title: { text: "SNR (dB)" } },
          yaxis: {
            ...BASE_LAYOUT.yaxis,
            title: { text: "Accuracy (%)" },
            range: [0, 105],
          },
          legend: { orientation: "h", y: 1.12, x: 0 },
        }}
        config={makePlotConfig("rf_accuracy_vs_snr")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
