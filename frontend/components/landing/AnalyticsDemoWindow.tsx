"use client";

import { useEffect, useRef, useState } from "react";

interface DemoPreset {
  id: string;
  label: string;
  modulation: string;
  confidence: string;
  snr: string;
  bw99: string;
  papr: string;
  anomalyStatus: "FLAGGED" | "NORMAL";
  anomalyScore: string;
  note: string;
  centerBins: number[];
  spurBin: number | null;
  constellation: [number, number][];
}

const PRESETS: DemoPreset[] = [
  {
    id: "qpsk_spur",
    label: "QPSK + CW Spur",
    modulation: "QPSK",
    confidence: "94.2%",
    snr: "12.1 dB",
    bw99: "185.4 kHz",
    papr: "6.42 dB",
    anomalyStatus: "FLAGGED",
    anomalyScore: "0.842",
    note: "Narrowband CW spur detected at +220 kHz offset (z = +4.18).",
    centerBins: [12, 16, 22, 38, 62, 78, 84, 79, 60, 36, 20, 14],
    spurBin: 19,
    constellation: [
      [0.7, 0.7],
      [-0.7, 0.7],
      [-0.7, -0.7],
      [0.7, -0.7],
      [0.74, 0.66],
      [-0.68, 0.73],
      [-0.72, -0.65],
      [0.65, -0.72],
    ],
  },
  {
    id: "16qam",
    label: "16QAM (20 dB)",
    modulation: "16QAM",
    confidence: "98.6%",
    snr: "20.4 dB",
    bw99: "240.0 kHz",
    papr: "7.85 dB",
    anomalyStatus: "NORMAL",
    anomalyScore: "0.214",
    note: "Clean 16-state amplitude/phase constellation within training bounds.",
    centerBins: [10, 14, 28, 55, 76, 86, 88, 85, 74, 52, 26, 13],
    spurBin: null,
    constellation: [
      [-0.95, -0.95],
      [-0.32, -0.95],
      [0.32, -0.95],
      [0.95, -0.95],
      [-0.95, -0.32],
      [-0.32, -0.32],
      [0.32, -0.32],
      [0.95, -0.32],
      [-0.95, 0.32],
      [-0.32, 0.32],
      [0.32, 0.32],
      [0.95, 0.32],
      [-0.95, 0.95],
      [-0.32, 0.95],
      [0.32, 0.95],
      [0.95, 0.95],
    ],
  },
  {
    id: "fm",
    label: "FM Wideband",
    modulation: "FM",
    confidence: "91.8%",
    snr: "17.6 dB",
    bw99: "312.5 kHz",
    papr: "0.14 dB",
    anomalyStatus: "NORMAL",
    anomalyScore: "0.189",
    note: "Constant-envelope frequency-modulated carrier (PAPR ~ 0 dB).",
    centerBins: [14, 24, 42, 66, 82, 74, 68, 76, 83, 64, 40, 22],
    spurBin: null,
    constellation: Array.from({ length: 16 }, (_, i) => [
      Math.cos((i / 16) * Math.PI * 2) * 0.92,
      Math.sin((i / 16) * Math.PI * 2) * 0.92,
    ]),
  },
];

function infernoColor(t: number): string {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.25) {
    const k = c / 0.25;
    return `rgb(${Math.round(12 + 65 * k)}, ${Math.round(8 + 14 * k)}, ${Math.round(34 + 68 * k)})`;
  }
  if (c < 0.55) {
    const k = (c - 0.25) / 0.3;
    return `rgb(${Math.round(77 + 125 * k)}, ${Math.round(22 + 38 * k)}, ${Math.round(102 - 20 * k)})`;
  }
  if (c < 0.85) {
    const k = (c - 0.55) / 0.3;
    return `rgb(${Math.round(202 + 48 * k)}, ${Math.round(60 + 115 * k)}, ${Math.round(82 - 52 * k)})`;
  }
  const k = (c - 0.85) / 0.15;
  return `rgb(${Math.round(250 + 5 * k)}, ${Math.round(175 + 75 * k)}, ${Math.round(30 + 150 * k)})`;
}

export function AnalyticsDemoWindow() {
  const [activeId, setActiveId] = useState<string>("qpsk_spur");
  const preset = PRESETS.find((p) => p.id === activeId) ?? PRESETS[0];
  const waterfallRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = waterfallRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    const cols = 48;
    const rows = 18;
    const cw = w / cols;
    const rh = h / rows;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const normX = (c - cols / 2) / (cols * 0.18);
        const signalEnv = Math.exp(-normX * normX);
        const fmRipple =
          preset.id === "fm"
            ? 0.22 * Math.sin(r * 0.7 + c * 0.35)
            : 0.08 * Math.sin(r * 1.1 + c * 0.9);
        const spur =
          preset.spurBin !== null && Math.abs(c - 38) <= 1 ? 0.55 : 0.0;
        const noise =
          0.12 * Math.abs(Math.sin(c * 12.9898 + r * 78.233));
        const val = Math.min(1, 0.1 + 0.68 * signalEnv + fmRipple + spur + noise);
        ctx.fillStyle = infernoColor(val);
        ctx.fillRect(c * cw, r * rh, Math.ceil(cw), Math.ceil(rh));
      }
    }
  }, [preset]);

  const spectrumBars = Array.from({ length: 24 }, (_, idx) => {
    const centerIdx = idx - 6;
    if (centerIdx >= 0 && centerIdx < preset.centerBins.length) {
      return preset.centerBins[centerIdx];
    }
    if (preset.spurBin !== null && idx === preset.spurBin) {
      return 94;
    }
    return 10 + ((idx * 7) % 7);
  });

  return (
    <div className="rounded-[var(--radius-md)] border border-[var(--border-strong)] bg-[var(--bg-surface)]/95 shadow-2xl overflow-hidden text-left">
      {/* Instrument Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[var(--accent-signal)]" />
          <span className="text-[11px] font-mono text-[var(--text-secondary)] tracking-tight">
            VSA-128 · Baseband Inspector
          </span>
        </div>

        <div className="flex items-center gap-1">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => setActiveId(p.id)}
              className={`px-2 py-1 rounded-[var(--radius-sm)] text-[11px] font-mono transition-colors ${
                p.id === preset.id
                  ? "bg-[var(--accent-signal-dim)] text-[var(--accent-signal)] border border-[var(--accent-signal)]/40"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-4 space-y-3">
        {/* Unified Readout Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-subtle)] border border-[var(--border-subtle)] rounded-[var(--radius-sm)] bg-[var(--bg-inset)] font-mono tabular-nums">
          <div className="px-3 py-2">
            <div className="text-[10px] font-sans text-[var(--text-muted)]">
              Predicted
            </div>
            <div className="text-sm font-semibold text-[var(--accent-signal)]">
              {preset.modulation}{" "}
              <span className="text-xs text-[var(--text-primary)]">
                ({preset.confidence})
              </span>
            </div>
          </div>
          <div className="px-3 py-2">
            <div className="text-[10px] font-sans text-[var(--text-muted)]">
              Est. SNR
            </div>
            <div className="text-sm font-semibold text-[var(--text-primary)]">
              {preset.snr}
            </div>
          </div>
          <div className="px-3 py-2">
            <div className="text-[10px] font-sans text-[var(--text-muted)]">
              99% OBW
            </div>
            <div className="text-sm font-semibold text-[var(--text-primary)]">
              {preset.bw99}
            </div>
          </div>
          <div className="px-3 py-2">
            <div className="text-[10px] font-sans text-[var(--text-muted)]">
              Anomaly
            </div>
            <div
              className={`text-sm font-semibold ${
                preset.anomalyStatus === "FLAGGED"
                  ? "text-[#fb7185]"
                  : "text-[var(--accent-emerald)]"
              }`}
            >
              {preset.anomalyStatus} ({preset.anomalyScore})
            </div>
          </div>
        </div>

        {/* Spectrum + Waterfall Pair */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* Welch PSD */}
          <div className="rounded border border-[#1F2735] bg-[#121722]/70 p-3">
            <div className="flex items-center justify-between text-[10px] font-mono text-[#8B949E] mb-2">
              <span>Welch PSD (dB/Hz)</span>
              <span className="text-[#2DD4BF]">PAPR {preset.papr}</span>
            </div>
            <div
              className="h-24 flex items-end gap-1"
              aria-label="Demo spectrum bar trace"
            >
              {spectrumBars.map((val, idx) => (
                <div
                  key={idx}
                  className="flex-1 rounded-t transition-all duration-300"
                  style={{
                    height: `${val}%`,
                    background:
                      preset.spurBin !== null && idx === preset.spurBin
                        ? "#FB7185"
                        : val > 55
                          ? "linear-gradient(to top, #0F766E, #2DD4BF)"
                          : "#1F2735",
                  }}
                />
              ))}
            </div>
          </div>

          {/* Inferno Spectrogram Waterfall */}
          <div className="rounded border border-[#1F2735] bg-[#121722]/70 p-3">
            <div className="flex items-center justify-between text-[10px] font-mono text-[#8B949E] mb-2">
              <span>Spectrogram / Waterfall</span>
              <span className="text-[#F59E0B]">Inferno</span>
            </div>
            <canvas
              ref={waterfallRef}
              width={280}
              height={96}
              className="w-full h-24 rounded border border-[#1F2735]/60"
              aria-label="Demo spectrogram waterfall heatmap"
            />
          </div>
        </div>

        {/* Constellation + Template Report Snippet */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-center">
          <div className="rounded border border-[#1F2735] bg-[#121722]/70 p-2.5 flex items-center gap-3">
            <svg
              viewBox="-1.3 -1.3 2.6 2.6"
              className="h-14 w-14 shrink-0 rounded bg-[#0B0E14] border border-[#1F2735]"
              aria-label="Demo IQ constellation"
            >
              <line
                x1="-1.2"
                y1="0"
                x2="1.2"
                y2="0"
                stroke="#1F2735"
                strokeWidth="0.05"
              />
              <line
                x1="0"
                y1="-1.2"
                x2="0"
                y2="1.2"
                stroke="#1F2735"
                strokeWidth="0.05"
              />
              {preset.constellation.map(([cx, cy], idx) => (
                <circle
                  key={idx}
                  cx={cx}
                  cy={-cy}
                  r="0.09"
                  fill="#2DD4BF"
                  opacity="0.9"
                />
              ))}
            </svg>
            <div className="text-[11px]">
              <div className="font-mono text-[#E6EDF3]">IQ Constellation</div>
              <div className="text-[#8B949E]">Normalized I/Q</div>
            </div>
          </div>

          <div className="sm:col-span-2 rounded border border-[#1F2735] bg-[#121722]/70 px-3 py-2.5 text-xs text-[#E6EDF3]/90">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#2DD4BF] block mb-0.5">
              Automated Summary
            </span>
            {preset.note}
          </div>
        </div>
      </div>
    </div>
  );
}
