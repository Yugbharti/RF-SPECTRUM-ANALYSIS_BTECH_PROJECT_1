"use client";

import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";

interface ConfusionMatrixChartProps {
  classes: string[];
  matrix: number[][] | null;
  loading?: boolean;
  error?: string | null;
}

export function ConfusionMatrixChart({
  classes,
  matrix,
  loading = false,
  error = null,
}: ConfusionMatrixChartProps) {
  return (
    <ChartFrame
      title="Confusion Matrix (Normalized)"
      subtitle="Held-out test split (disjoint recording IDs)"
      loading={loading}
      error={error}
      ariaLabel="Normalized confusion matrix heatmap"
    >
      <Plot
        data={
          matrix
            ? [
                {
                  x: classes,
                  y: classes,
                  z: matrix,
                  type: "heatmap",
                  colorscale: "Viridis",
                  zmin: 0,
                  zmax: 1,
                  text: matrix.map((row) =>
                    row.map((v) => `${(v * 100).toFixed(0)}%`),
                  ) as unknown as string[],
                  texttemplate: "%{text}",
                },
              ]
            : []
        }
        layout={{
          ...BASE_LAYOUT,
          height: 360,
          margin: { l: 70, r: 20, t: 24, b: 60 },
          xaxis: { ...BASE_LAYOUT.xaxis, title: { text: "Predicted" } },
          yaxis: {
            ...BASE_LAYOUT.yaxis,
            title: { text: "True" },
            autorange: "reversed",
          },
        }}
        config={makePlotConfig("rf_confusion_matrix")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
