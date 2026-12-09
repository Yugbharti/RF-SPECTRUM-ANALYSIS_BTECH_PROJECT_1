"use client";

import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";
import type { ConstellationResponse } from "@/types/api";

interface ConstellationChartProps {
  data: ConstellationResponse | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
}

export function ConstellationChart({
  data,
  loading = false,
  error = null,
  onRetry,
}: ConstellationChartProps) {
  return (
    <ChartFrame
      title="IQ Constellation"
      subtitle="Power-normalized scatter (<= 4,000 samples)"
      loading={loading}
      error={error}
      onRetry={onRetry}
      ariaLabel="IQ constellation scatter plot"
    >
      <Plot
        data={
          data
            ? [
                {
                  x: data.i,
                  y: data.q,
                  type: "scatter",
                  mode: "markers",
                  marker: {
                    color: "#2DD4BF",
                    size: 3,
                    opacity: 0.55,
                  },
                },
              ]
            : []
        }
        layout={{
          ...BASE_LAYOUT,
          height: 280,
          xaxis: {
            ...BASE_LAYOUT.xaxis,
            title: { text: "In-Phase (I)" },
            scaleanchor: "y",
            scaleratio: 1,
          },
          yaxis: {
            ...BASE_LAYOUT.yaxis,
            title: { text: "Quadrature (Q)" },
          },
        }}
        config={makePlotConfig("rf_constellation")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
