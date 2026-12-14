"use client";

import dynamic from "next/dynamic";
import type { Config, Layout } from "plotly.js";

const Plot = dynamic(
  async () => {
    const [Plotly, factoryMod] = await Promise.all([
      import("plotly.js-dist-min"),
      import("react-plotly.js/factory"),
    ]);
    const createPlotlyComponent = factoryMod.default;
    return createPlotlyComponent(Plotly.default ?? Plotly);
  },
  {
    ssr: false,
    loading: () => (
      <div className="h-64 w-full rounded-[var(--radius-sm)] bg-[var(--bg-inset)] animate-pulse motion-reduce:animate-none border border-[var(--border-subtle)]" />
    ),
  },
);

export const BASE_LAYOUT: Partial<Layout> = {
  paper_bgcolor: "#10151d",
  plot_bgcolor: "#0b0f15",
  font: {
    color: "#e6edf5",
    family: '"IBM Plex Sans", "Segoe UI", system-ui, sans-serif',
    size: 11,
  },
  margin: { l: 56, r: 20, t: 24, b: 44 },
  xaxis: {
    gridcolor: "#1e2736",
    zerolinecolor: "#1e2736",
    linecolor: "#2c394f",
  },
  yaxis: {
    gridcolor: "#1e2736",
    zerolinecolor: "#1e2736",
    linecolor: "#2c394f",
  },
  hoverlabel: {
    bgcolor: "#10151d",
    bordercolor: "#2dd4bf",
    font: { color: "#e6edf5", size: 11 },
  },
};

export function makePlotConfig(filename: string): Partial<Config> {
  return {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
    toImageButtonOptions: {
      format: "png",
      filename,
      scale: 2,
    },
  };
}

export default Plot;
