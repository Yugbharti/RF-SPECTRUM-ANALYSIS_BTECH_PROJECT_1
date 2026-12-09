"use client";

import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";
import type { SpectrogramResponse } from "@/types/api";
import type { ReactNode } from "react";

interface SpectrogramChartProps {
  data: SpectrogramResponse | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  action?: ReactNode;
}

function percentileBounds(matrix: number[][]): [number, number] {
  const flat: number[] = [];
  for (const row of matrix) {
    for (const v of row) {
      if (Number.isFinite(v)) flat.push(v);
    }
  }
  if (flat.length === 0) return [-120, 0];
  flat.sort((a, b) => a - b);
  const lo = flat[Math.floor(flat.length * 0.05)] ?? flat[0];
  const hi = flat[Math.floor(flat.length * 0.99)] ?? flat[flat.length - 1];
  return lo < hi ? [lo, hi] : [lo - 10, hi + 10];
}

export function SpectrogramChart({
  data,
  loading = false,
  error = null,
  onRetry,
  action,
}: SpectrogramChartProps) {
  const [zmin, zmax] = data ? percentileBounds(data.power_db) : [-100, 0];

  return (
    <ChartFrame
      title="Spectrogram / Waterfall"
      subtitle="Time vs. frequency power density (Inferno scale, 5th-99th percentile contrast)"
      loading={loading}
      error={error}
      onRetry={onRetry}
      action={action}
      ariaLabel="Interactive spectrogram waterfall heatmap"
    >
      <Plot
        data={
          data
            ? [
                {
                  x: data.freq_hz,
                  y: data.time_s,
                  z: data.power_db,
                  type: "heatmap",
                  colorscale: "Inferno",
                  zmin,
                  zmax,
                  colorbar: {
                    title: { text: "dB", side: "right" },
                    thickness: 12,
                  },
                },
              ]
            : []
        }
        layout={{
          ...BASE_LAYOUT,
          height: 340,
          xaxis: {
            ...BASE_LAYOUT.xaxis,
            title: { text: "Frequency (Hz)" },
          },
          yaxis: {
            ...BASE_LAYOUT.yaxis,
            title: { text: "Time (s)" },
          },
        }}
        config={makePlotConfig("rf_spectrogram")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
