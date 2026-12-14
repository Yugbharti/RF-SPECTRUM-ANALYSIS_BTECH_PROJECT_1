"use client";

import Link from "next/link";
import { useCallback, useRef, useState } from "react";
import { BrandIntro } from "@/components/common/BrandIntro";
import { BrandLogo } from "@/components/common/BrandLogo";
import { AnalyticsDemoWindow } from "@/components/landing/AnalyticsDemoWindow";
import GradientASCII from "@/components/landing/GradientASCII";
import LaserFlow from "@/components/landing/LaserFlow";
import VariableProximity from "@/components/landing/VariableProximity";

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "Ingest or Synthesize IQ",
    desc: "Upload .npy, .npz, .csv, or .complex64 captures up to 100 MB, load built-in samples, or synthesize deterministic baseband waveforms.",
  },
  {
    step: "02",
    title: "Bounded DSP & Filtering",
    desc: "Apply zero-phase Butterworth or IIR notch filters, then compute Hann-windowed FFT, Welch PSD, Inferno spectrograms, OBW, and PAPR.",
  },
  {
    step: "03",
    title: "Classify & Score Anomalies",
    desc: "Run 51-feature HistGB, 1D-CNN, Hybrid Fusion, RF, or RBF SVM modulation classifiers alongside Isolation Forest anomaly scoring.",
  },
  {
    step: "04",
    title: "Compare & Export Reports",
    desc: "Overlay 2–6 captures simultaneously, inspect plain-English or Ollama briefs, and export PDF, Markdown, CSV, JSON, or chart PNGs.",
  },
];

const SPECIFICATIONS = [
  {
    label: "IQ Validation & Storage",
    detail:
      "Finite-sample and length checks (≥ 1,024 samples), SHA-256 deduplication, PostgreSQL metadata, and branch-scoped S3 object storage.",
  },
  {
    label: "Interactive Plot Workbench",
    detail:
      "Zoomable Welch PSD & FFT overlays, percentile-scaled Inferno waterfall, min/max-decimated time waveform, and normalized I/Q constellation.",
  },
  {
    label: "Multi-Paradigm AMC",
    detail:
      "11-class RadioML 2016.10A support across HistGB, Hybrid Fusion (1D-CNN + HistGB), Random Forest, and RBF SVM with selective abstention.",
  },
  {
    label: "Z-Score Anomaly Attribution",
    detail:
      "Isolation Forest (3.17% normal FPR, 0.8091 novelty AUROC) ranks top deviating statistical and spectral features with explicit z-scores.",
  },
  {
    label: "Multi-Signal Overlay",
    detail:
      "Compare up to 6 stored captures on a single Welch PSD axis with per-signal SNR, occupied bandwidth, and classification readouts.",
  },
  {
    label: "Authenticated Workspaces",
    detail:
      "Per-user signal library and analysis isolation via Neon Managed Auth (email/password and Google OAuth).",
  },
];

export default function LandingPage() {
  const [showIntro, setShowIntro] = useState(true);
  const handleIntroDone = useCallback(() => setShowIntro(false), []);
  const analyticsWindowRef = useRef<HTMLDivElement | null>(null);
  const heroTextRef = useRef<HTMLDivElement | null>(null);

  return (
    <div className="relative min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)] overflow-x-hidden flex flex-col">
      {showIntro && (
        <BrandIntro
          subtitle="Spectrum Intelligence Platform"
          durationMs={2100}
          onComplete={handleIntroDone}
        />
      )}

      {/* WebGL2 ASCII Gradient Background */}
      <div className="fixed inset-0 z-0 pointer-events-none">
        <GradientASCII
          colors={["#090c10", "#0f766e", "#2dd4bf", "#a5f3fc"]}
          shape="horizon"
          characters=" .:=+*xX0S8#@"
          cellSize={16}
          density={0.82}
          glyphOpacity={0.78}
          gradientOpacity={0.78}
          glow={0.2}
          flicker={0.16}
          flow={0.5}
          speed={0.85}
          mouseInteraction={true}
          clickEffect="wave"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[var(--bg-canvas)]/75 via-[var(--bg-canvas)]/60 to-[var(--bg-canvas)]" />
      </div>

      {/* Hero Wrapper with LaserFlow */}
      <div className="relative z-10">
        <div className="hidden lg:block absolute inset-0 pointer-events-none z-0">
          <LaserFlow
            surfaceRef={analyticsWindowRef}
            beamPosition={0.72}
            color="#2dd4bf"
            intensity={1.5}
            beamWidth={1.3}
            flare={1.2}
            spread={1.05}
            spill={0.25}
            fog={0.2}
            dust={1.2}
            speed={1.15}
          />
        </div>

        {/* Top Navigation */}
        <header className="relative z-20 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/80 backdrop-blur-md">
          <div className="max-w-7xl mx-auto px-6 py-3.5 flex items-center justify-between gap-4">
            <Link
              href="/"
              className="flex items-center gap-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-signal)] rounded-[var(--radius-sm)]"
            >
              <BrandLogo className="h-6 w-auto text-[var(--accent-signal)]" />
              <div>
                <span className="text-[10px] font-mono tracking-wider text-[var(--text-muted)] block">
                  RF WORKBENCH
                </span>
                <span className="text-sm font-semibold text-[var(--text-primary)] leading-tight">
                  Spectrum Intelligence
                </span>
              </div>
            </Link>

            <nav className="flex items-center gap-2.5 text-xs font-medium">
              <Link
                href="/dashboard"
                className="px-2.5 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors hidden sm:inline-block"
              >
                Dashboard
              </Link>
              <Link
                href="/analyzer"
                className="px-2.5 py-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors hidden sm:inline-block"
              >
                Analyzer
              </Link>
              <Link href="/auth/sign-in" className="btn-secondary">
                Sign in
              </Link>
              <Link href="/dashboard" className="btn-primary">
                Open Workbench
              </Link>
            </nav>
          </div>
        </header>

        {/* Split Hero */}
        <section className="relative z-10 max-w-7xl mx-auto w-full px-6 pt-12 pb-16 lg:pt-16 lg:pb-24">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
            <div ref={heroTextRef} className="lg:col-span-5 lg:pt-6 space-y-5">
              <div className="leading-tight tracking-tight">
                <VariableProximity
                  label="Decode Every Signal"
                  containerRef={heroTextRef}
                  fromFontVariationSettings="'wght' 450, 'opsz' 14"
                  toFontVariationSettings="'wght' 950, 'opsz' 40"
                  fromColor="#FFFFFF"
                  toColor="#2DD4BF"
                  radius={115}
                  falloff="gaussian"
                  smoothing={0.2}
                  scale={1.06}
                  lift={0.04}
                  idleWave={true}
                  fontSize={52}
                />
              </div>

              <h1 className="text-lg md:text-xl font-semibold tracking-tight leading-snug text-[var(--text-primary)]">
                Baseband IQ Analysis, Modulation Classification, and Anomaly
                Diagnostics.
              </h1>

              <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
                Load{" "}
                <code className="font-mono text-[var(--accent-signal)]">.npy</code>,{" "}
                <code className="font-mono text-[var(--accent-signal)]">.npz</code>,{" "}
                <code className="font-mono text-[var(--accent-signal)]">.csv</code>, or{" "}
                <code className="font-mono text-[var(--accent-signal)]">.complex64</code>{" "}
                captures—or synthesize calibrated test waveforms. Inspect Welch
                PSD traces, Inferno waterfalls, and constellations across 11
                RadioML and 7 textbook modulation schemes.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Link href="/analyzer" className="btn-primary px-4 py-2 text-xs">
                  Launch Signal Analyzer
                </Link>
                <Link href="/dashboard" className="btn-secondary px-4 py-2 text-xs">
                  View Workbench
                </Link>
              </div>
            </div>

            <div className="lg:col-span-7 lg:pl-8 xl:pl-12 lg:mt-16 xl:mt-24">
              <div ref={analyticsWindowRef}>
                <AnalyticsDemoWindow />
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Main Content */}
      <main className="relative z-10 flex-1 space-y-16 pb-20">
        {/* 4-Stage Pipeline Strip */}
        <section className="max-w-7xl mx-auto px-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 mb-5">
            <h2 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Signal Processing Pipeline
            </h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Every spectrum trace, classification, and anomaly score is computed
              directly on your capture.
            </p>
          </div>

          <div className="readout-strip grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-subtle)] bg-[var(--bg-surface)]/90">
            {PIPELINE_STAGES.map((item) => (
              <div key={item.step} className="p-5 space-y-2">
                <div className="text-[11px] font-mono tabular-nums text-[var(--accent-signal)]">
                  STAGE {item.step}
                </div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  {item.title}
                </h3>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                  {item.desc}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Application Use Cases */}
        <section className="max-w-7xl mx-auto px-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
            <h2 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Diagnostic Workflows
            </h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Built for offline IQ analysis, modulation benchmarking, and
              interference hunting without SDR hardware.
            </p>
          </div>

          <div className="space-y-6">
            <div className="instrument-panel bg-[var(--bg-surface)]/90 overflow-hidden grid grid-cols-1 md:grid-cols-12 items-center">
              <div className="md:col-span-6 p-4 bg-[var(--bg-inset)] border-b md:border-b-0 md:border-r border-[var(--border-subtle)]">
                <div className="h-56 md:h-68 w-full rounded-[var(--radius-sm)] bg-[#f4f7fa] p-3 flex items-center justify-center">
                  <img
                    src="/images/burst-signal.png"
                    alt="Energy plot showing transient burst signal detection"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
              </div>
              <div className="md:col-span-6 p-6 md:p-8 space-y-3">
                <span className="text-[11px] font-mono text-[var(--accent-signal)]">
                  Interference Diagnostics
                </span>
                <h3 className="text-base font-semibold text-[var(--text-primary)]">
                  CW Spur Hunting &amp; Burst Inspection
                </h3>
                <p className="text-xs md:text-sm text-[var(--text-secondary)] leading-relaxed">
                  Inspect baseband captures in frequency and time simultaneously.
                  Isolate narrowband CW spurs, transient energy bursts, occupied
                  bandwidth shifts, and PAPR spikes with z-score attribution.
                </p>
                <div className="pt-1">
                  <Link
                    href="/anomalies"
                    className="text-xs font-mono text-[var(--accent-signal)] hover:underline"
                  >
                    Open Anomaly Inspector →
                  </Link>
                </div>
              </div>
            </div>

            <div className="instrument-panel bg-[var(--bg-surface)]/90 overflow-hidden grid grid-cols-1 md:grid-cols-12 items-center">
              <div className="md:col-span-6 p-6 md:p-8 space-y-3 order-2 md:order-1">
                <span className="text-[11px] font-mono text-[var(--accent-amber)]">
                  Modulation Benchmarking
                </span>
                <h3 className="text-base font-semibold text-[var(--text-primary)]">
                  Multi-Paradigm AMC Evaluation
                </h3>
                <p className="text-xs md:text-sm text-[var(--text-secondary)] leading-relaxed">
                  Synthesize AM, FM, BPSK, QPSK, 8PSK, 16QAM, and RadioML-like
                  waveforms across -20 to 40 dB SNR with deterministic seeds.
                  Compare Random Forest, RBF SVM, HistGB, and 1D-CNN curves.
                </p>
                <div className="pt-1">
                  <Link
                    href="/classification"
                    className="text-xs font-mono text-[var(--accent-amber)] hover:underline"
                  >
                    Open Model Evaluation →
                  </Link>
                </div>
              </div>
              <div className="md:col-span-6 p-4 bg-[var(--bg-inset)] border-b md:border-b-0 md:border-l border-[var(--border-subtle)] order-1 md:order-2">
                <div className="h-56 md:h-68 w-full rounded-[var(--radius-sm)] bg-[#f4f7fa] p-3 flex items-center justify-center">
                  <img
                    src="/images/rf-signal-diagram.png"
                    alt="RF signal amplitude and wavelength propagation diagram"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Technical Specifications Ledger */}
        <section className="max-w-7xl mx-auto px-6">
          <div className="mb-5">
            <h2 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              Platform Specifications
            </h2>
          </div>

          <div className="instrument-panel bg-[var(--bg-surface)]/90 divide-y divide-[var(--border-subtle)] grid grid-cols-1 md:grid-cols-2 md:divide-y-0">
            {SPECIFICATIONS.map((spec, idx) => (
              <div
                key={spec.label}
                className={`p-4 md:p-5 space-y-1 border-[var(--border-subtle)] ${
                  idx % 2 === 0 ? "md:border-r" : ""
                } ${idx < SPECIFICATIONS.length - 2 ? "md:border-b" : ""}`}
              >
                <div className="text-xs font-mono font-medium text-[var(--text-primary)]">
                  {spec.label}
                </div>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                  {spec.detail}
                </p>
              </div>
            ))}
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/95">
        <div className="max-w-7xl mx-auto px-6 py-8 space-y-5">
          <div className="flex flex-col md:flex-row items-center justify-between gap-5">
            <div className="flex items-center gap-3">
              <BrandLogo className="h-5 w-auto text-[var(--accent-signal)]" />
              <div>
                <span className="text-sm font-semibold text-[var(--text-primary)] block">
                  RF Spectrum Intelligence
                </span>
                <span className="text-xs text-[var(--text-muted)]">
                  FastAPI · SciPy · scikit-learn · PyTorch · Neon Postgres &amp;
                  Object Storage
                </span>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-center gap-5 text-xs text-[var(--text-secondary)]">
              <Link href="/dashboard" className="hover:text-[var(--accent-signal)]">
                Dashboard
              </Link>
              <Link href="/analyzer" className="hover:text-[var(--accent-signal)]">
                Analyzer
              </Link>
              <Link href="/classification" className="hover:text-[var(--accent-signal)]">
                Classification
              </Link>
              <Link href="/anomalies" className="hover:text-[var(--accent-signal)]">
                Anomalies
              </Link>
              <Link href="/history" className="hover:text-[var(--accent-signal)]">
                History
              </Link>
              <Link href="/auth/sign-in" className="hover:text-[var(--accent-signal)]">
                Sign in
              </Link>
            </div>
          </div>

          <div className="pt-4 border-t border-[var(--border-subtle)] flex flex-col sm:flex-row items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
            <span>
              DSP metrics are estimates on finite windows; classifiers trained on
              RadioML 2016.10A and synthetic IQ.
            </span>
            <span>
              Anomaly scores reflect statistical deviation from training data.
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
