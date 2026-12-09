"use client";

import { useState } from "react";
import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";
import type { WaveformResponse } from "@/types/api";

interface WaveformChartProps {
  data: WaveformResponse | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
}

export function WaveformChart({
  data,
  loading = false,
  error = null,
  onRetry,
}: WaveformChartProps) {
  const [channel, setChannel] = useState<"iq" | "mag">("iq");

  const traces: Plotly.Data[] = [];
  if (data) {
    if (channel === "iq") {
      traces.push(
        {
          x: data.time_s,
          y: data.i,
          type: "scatter",
          mode: "lines",
          name: "In-phase (I)",
          line: { color: "#2DD4BF", width: 1.2 },
        },
        {
          x: data.time_s,
          y: data.q,
          type: "scatter",
          mode: "lines",
          name: "Quadrature (Q)",
          line: { color: "#F59E0B", width: 1.1 },
        },
      );
    } else {
      traces.push({
        x: data.time_s,
        y: data.magnitude,
        type: "scatter",
        mode: "lines",
        name: "Envelope |x|",
        line: { color: "#2DD4BF", width: 1.3 },
      });
    }
  }

  return (
    <ChartFrame
      title="Time-Domain Waveform"
      subtitle="Min/max-preserving decimation (<= 5,000 points)"
      loading={loading}
      error={error}
      onRetry={onRetry}
      ariaLabel="Time-domain IQ and envelope waveform chart"
      action={
        <div className="flex items-center gap-1 text-xs">
          {(
            [
              { id: "iq", label: "I / Q" },
              { id: "mag", label: "|x| Mag" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setChannel(opt.id)}
              className={`px-2 py-1 rounded font-mono text-[11px] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] ${
                channel === opt.id
                  ? "bg-[#2DD4BF]/15 text-[#2DD4BF] border border-[#2DD4BF]/40"
                  : "text-[#8B949E] hover:text-[#E6EDF3] border border-[#1F2735]"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      }
    >
      <Plot
        data={traces}
        layout={{
          ...BASE_LAYOUT,
          height: 280,
          xaxis: { ...BASE_LAYOUT.xaxis, title: { text: "Time (s)" } },
          yaxis: { ...BASE_LAYOUT.yaxis, title: { text: "Amplitude" } },
          legend: { orientation: "h", y: 1.12, x: 0 },
        }}
        config={makePlotConfig("rf_waveform")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
