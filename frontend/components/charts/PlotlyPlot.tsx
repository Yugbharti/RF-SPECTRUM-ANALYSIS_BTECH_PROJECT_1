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
      <div className="h-64 w-full rounded bg-[#0B0E14] animate-pulse motion-reduce:animate-none border border-[#1F2735]" />
    ),
  },
);

export const BASE_LAYOUT: Partial<Layout> = {
  paper_bgcolor: "#121722",
  plot_bgcolor: "#0B0E14",
  font: {
    color: "#E6EDF3",
    family: '"Inter", "Segoe UI", system-ui, sans-serif',
    size: 11,
  },
  margin: { l: 56, r: 20, t: 24, b: 44 },
  xaxis: {
    gridcolor: "#1F2735",
    zerolinecolor: "#1F2735",
    linecolor: "#1F2735",
  },
  yaxis: {
    gridcolor: "#1F2735",
    zerolinecolor: "#1F2735",
    linecolor: "#1F2735",
  },
  hoverlabel: {
    bgcolor: "#121722",
    bordercolor: "#2DD4BF",
    font: { color: "#E6EDF3", size: 11 },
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
