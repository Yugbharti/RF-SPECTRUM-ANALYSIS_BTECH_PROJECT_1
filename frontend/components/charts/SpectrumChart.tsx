"use client";

import { useState } from "react";
import Plot, { BASE_LAYOUT, makePlotConfig } from "./PlotlyPlot";
import { ChartFrame } from "./ChartFrame";
import type { SpectrumResponse } from "@/types/api";

interface SpectrumChartProps {
  data: SpectrumResponse | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  title?: string;
  overlay?: { label: string; data: SpectrumResponse } | null;
}

export function SpectrumChart({
  data,
  loading = false,
  error = null,
  onRetry,
  title = "Spectrum & Welch PSD",
  overlay = null,
}: SpectrumChartProps) {
  const [traceMode, setTraceMode] = useState<"psd" | "fft" | "both">("psd");

  const traces: Plotly.Data[] = [];
  if (data) {
    if (traceMode === "psd" || traceMode === "both") {
      traces.push({
        x: data.freq_hz,
        y: data.psd_db,
        type: "scatter",
        mode: "lines",
        name: "Welch PSD (dB/Hz)",
        line: { color: "#2DD4BF", width: 1.5 },
      });
    }
    if (traceMode === "fft" || traceMode === "both") {
      traces.push({
        x: data.freq_hz,
        y: data.magnitude_db,
        type: "scatter",
        mode: "lines",
        name: "FFT Magnitude (dB)",
        line: { color: "#8B949E", width: 1.1 },
      });
    }
  }
  if (overlay) {
    traces.push({
      x: overlay.data.freq_hz,
      y: overlay.data.psd_db,
      type: "scatter",
      mode: "lines",
      name: overlay.label,
      line: { color: "#F59E0B", width: 1.4, dash: "dot" },
    });
  }

  return (
    <ChartFrame
      title={title}
      subtitle={
        data?.absolute
          ? "Absolute RF frequency (Hz)"
          : "Baseband frequency offset (Hz)"
      }
      loading={loading}
      error={error}
      onRetry={onRetry}
      ariaLabel="Interactive frequency spectrum and power spectral density chart"
      action={
        !overlay && (
          <div className="flex items-center gap-1 text-xs">
            {(["psd", "fft", "both"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setTraceMode(mode)}
                className={`px-2 py-1 rounded uppercase font-mono text-[11px] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] ${
                  traceMode === mode
                    ? "bg-[#2DD4BF]/15 text-[#2DD4BF] border border-[#2DD4BF]/40"
                    : "text-[#8B949E] hover:text-[#E6EDF3] border border-[#1F2735]"
                }`}
              >
                {mode}
              </button>
            ))}
          </div>
        )
      }
    >
      <Plot
        data={traces}
        layout={{
          ...BASE_LAYOUT,
          height: 320,
          xaxis: {
            ...BASE_LAYOUT.xaxis,
            title: {
              text: data?.absolute
                ? "Frequency (Hz)"
                : "Baseband Offset (Hz)",
            },
          },
          yaxis: {
            ...BASE_LAYOUT.yaxis,
            title: { text: "Relative Power (dB)" },
          },
          legend: { orientation: "h", y: 1.12, x: 0 },
        }}
        config={makePlotConfig("rf_spectrum")}
        useResizeHandler
        className="w-full"
      />
    </ChartFrame>
  );
}
