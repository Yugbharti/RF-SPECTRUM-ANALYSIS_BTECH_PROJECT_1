"use client";

import Link from "next/link";
import { useCallback, useRef, useState } from "react";
import { BrandIntro } from "@/components/common/BrandIntro";
import { BrandLogo } from "@/components/common/BrandLogo";
import { AnalyticsDemoWindow } from "@/components/landing/AnalyticsDemoWindow";
import GradientASCII from "@/components/landing/GradientASCII";
import LaserFlow from "@/components/landing/LaserFlow";
import VariableProximity from "@/components/landing/VariableProximity";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Ingest or Synthesize IQ",
    desc: "Upload .npy, .npz, .csv, or .complex64 captures up to 100 MB, load 10 built-in samples, or generate 7 synthetic modulations.",
  },
  {
    step: "02",
    title: "Compute Bounded DSP",
    desc: "Run Hann-windowed FFT, Welch PSD, Inferno spectrograms, SNR estimation, 99% occupied bandwidth, spectral entropy, and PAPR.",
  },
  {
    step: "03",
    title: "Classify & Flag Anomalies",
    desc: "Extract 29 scale-invariant features for Random Forest & RBF SVM classification plus Isolation Forest anomaly scoring.",
  },
  {
    step: "04",
    title: "Report, Compare & Export",
    desc: "Generate plain-English template briefs, overlay two spectra side-by-side, and export CSV, JSON, Markdown, or chart PNGs.",
  },
];

const FEATURES = [
  {
    title: "Multi-Format IQ Validation",
    detail:
      "Strict checks on extension, finite samples, minimum length (1,024), sample rate, and SHA-256 content-addressed deduplication.",
  },
  {
    title: "Interactive Plotly Workbench",
    detail:
      "Zoomable spectrum, percentile-scaled Inferno waterfall, min/max-decimated waveform, and normalized constellation with 1-click PNG export.",
  },
  {
    title: "Dual ML Models + Evaluation",
    detail:
      "Random Forest (79.17% test accuracy, 99.17% at 20 dB) and RBF SVM with confusion matrices and accuracy-vs-SNR curves.",
  },
  {
    title: "Z-Score Anomaly Attribution",
    detail:
      "Isolation Forest (2.15% normal FPR) surfaces the top deviating features with z-scores and honest statistical disclaimers.",
  },
  {
    title: "Neon Postgres + Object Storage",
    detail:
      "Persistent immutable analyses, soft-delete and purge controls, and branch-scoped S3 storage for uploaded IQ captures.",
  },
  {
    title: "Neon Auth + Google OAuth",
    detail:
      "Per-user signal and history isolation with email/password sign-up and Google OAuth.",
  },
];

export default function LandingPage() {
  const [showIntro, setShowIntro] = useState(true);
  const handleIntroDone = useCallback(() => setShowIntro(false), []);
  const analyticsWindowRef = useRef<HTMLDivElement | null>(null);
  const heroTextRef = useRef<HTMLDivElement | null>(null);

  return (
    <div className="relative min-h-screen bg-[#0B0E14] text-[#E6EDF3] overflow-x-hidden flex flex-col">
      {showIntro && (
        <BrandIntro
          subtitle="Spectrum Intelligence Platform"
          durationMs={2100}
          onComplete={handleIntroDone}
        />
      )}

      {/* Interactive WebGL2 ASCII Gradient Background */}
      <div className="fixed inset-0 z-0 pointer-events-none">
        <GradientASCII
          colors={["#0B0E14", "#0F766E", "#2DD4BF", "#A5F3FC"]}
          shape="horizon"
          characters=" .:=+*xX0S8#@"
          cellSize={16}
          density={0.82}
          glyphOpacity={0.8}
          gradientOpacity={0.8}
          glow={0.22}
          flicker={0.18}
          flow={0.55}
          speed={0.9}
          mouseInteraction={true}
          clickEffect="wave"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#0B0E14]/75 via-[#0B0E14]/55 to-[#0B0E14]" />
      </div>

      {/* Hero Wrapper with LaserFlow coming all the way from the top */}
      <div className="relative z-10">
        {/* LaserFlow spanning from the very top edge down onto the center of the right-side Analytics Window */}
        <div className="hidden lg:block absolute inset-0 pointer-events-none z-0">
          <LaserFlow
            surfaceRef={analyticsWindowRef}
            beamPosition={0.72}
            color="#2DD4BF"
            intensity={1.6}
            beamWidth={1.35}
            flare={1.25}
            spread={1.1}
            spill={0.25}
            fog={0.2}
            dust={1.3}
            speed={1.25}
          />
        </div>

        {/* Top Navigation */}
        <header className="relative z-20 border-b border-[#1F2735]/80 bg-[#0B0E14]/65 backdrop-blur-md">
          <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between gap-4">
            <Link
              href="/"
              className="flex items-center gap-3 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] rounded"
            >
              <BrandLogo className="h-7 w-auto text-[#2DD4BF]" />
              <div>
                <span className="text-[10px] font-mono uppercase tracking-widest text-[#2DD4BF] block">
                  RF Workbench
                </span>
                <span className="text-sm font-semibold text-[#E6EDF3]">
                  Spectrum Intelligence
                </span>
              </div>
            </Link>

            <nav className="flex items-center gap-3 text-xs font-medium">
              <Link
                href="/dashboard"
                className="px-3 py-1.5 rounded text-[#8B949E] hover:text-[#E6EDF3] transition-colors"
              >
                Dashboard
              </Link>
              <Link
                href="/analyzer"
                className="px-3 py-1.5 rounded text-[#8B949E] hover:text-[#E6EDF3] transition-colors"
              >
                Analyzer
              </Link>
              <Link
                href="/auth/sign-in"
                className="px-3.5 py-1.5 rounded border border-[#1F2735] bg-[#121722]/80 text-[#E6EDF3] hover:border-[#2DD4BF] transition-colors"
              >
                Sign in
              </Link>
              <Link
                href="/dashboard"
                className="px-3.5 py-1.5 rounded bg-[#2DD4BF] text-[#0B0E14] font-semibold hover:opacity-90 transition-opacity"
              >
                Open Workbench
              </Link>
            </nav>
          </div>
        </header>

        {/* Split Hero: Content on Left, Demo Analytics Window on Right */}
        <section className="relative z-10 max-w-7xl mx-auto w-full px-6 pt-14 pb-20 lg:pt-20 lg:pb-24">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-start">
            {/* Left: Written Content */}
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

              <h1 className="text-xl md:text-2xl font-semibold tracking-tight leading-snug text-[#E6EDF3]">
                From Raw IQ Captures to{" "}
                <span className="text-[#2DD4BF]">
                  Plain-English Signal Intelligence.
                </span>
              </h1>

              <p className="text-sm md:text-base text-[#E6EDF3]/80 leading-relaxed">
                Upload{" "}
                <code className="font-mono text-[#2DD4BF]">.npy</code>,{" "}
                <code className="font-mono text-[#2DD4BF]">.npz</code>,{" "}
                <code className="font-mono text-[#2DD4BF]">.csv</code>, or{" "}
                <code className="font-mono text-[#2DD4BF]">.complex64</code>{" "}
                captures—or synthesize signals on demand. Inspect Welch PSD
                spectra, Inferno waterfalls, and constellations, classify 7
                modulation schemes, and flag statistical anomalies.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-2">
                <Link
                  href="/analyzer"
                  className="px-5 py-2.5 rounded bg-[#2DD4BF] text-[#0B0E14] text-sm font-semibold hover:opacity-90 transition-opacity focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  Launch Signal Analyzer
                </Link>
                <Link
                  href="/dashboard"
                  className="px-5 py-2.5 rounded border border-[#1F2735] bg-[#121722]/85 backdrop-blur-sm text-sm font-medium text-[#E6EDF3] hover:border-[#2DD4BF] transition-colors focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  View Dashboard
                </Link>
              </div>
            </div>

            {/* Right: Interactive Analytics Demo Window (Laser target) */}
            <div className="lg:col-span-7 lg:pl-8 xl:pl-14 lg:mt-20 xl:mt-28">
              <div ref={analyticsWindowRef} className="rounded-xl">
                <AnalyticsDemoWindow />
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Main Content Sections */}
      <main className="relative z-10 flex-1 space-y-20 pb-20">
        {/* What It Does — Pipeline Overview */}
        <section className="max-w-7xl mx-auto px-6">
          <div className="text-center max-w-2xl mx-auto mb-10 space-y-2">
            <span className="text-xs font-mono uppercase tracking-widest text-[#2DD4BF]">
              How It Works
            </span>
            <h2 className="text-2xl md:text-3xl font-semibold text-[#E6EDF3]">
              End-to-End IQ Signal Pipeline
            </h2>
            <p className="text-sm text-[#8B949E]">
              Every metric, spectrum trace, classification, and anomaly score is
              computed in real time on your capture—never mocked.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {PIPELINE_STEPS.map((item) => (
              <div
                key={item.step}
                className="rounded-lg border border-[#1F2735] bg-[#121722]/90 backdrop-blur-md p-5 space-y-2"
              >
                <div className="text-xs font-mono text-[#2DD4BF]">
                  STEP {item.step}
                </div>
                <h3 className="text-sm font-semibold text-[#E6EDF3]">
                  {item.title}
                </h3>
                <p className="text-xs text-[#8B949E] leading-relaxed">
                  {item.desc}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Where It Applies — Visual Use Cases */}
        <section className="max-w-7xl mx-auto px-6">
          <div className="text-center max-w-2xl mx-auto mb-10 space-y-2">
            <span className="text-xs font-mono uppercase tracking-widest text-[#2DD4BF]">
              Applications
            </span>
            <h2 className="text-2xl md:text-3xl font-semibold text-[#E6EDF3]">
              Where RF Spectrum Intelligence Applies
            </h2>
            <p className="text-sm text-[#8B949E]">
              Built for offline IQ signal analysis, modulation research, and
              interference diagnostics (no SDR hardware required).
            </p>
          </div>

          <div className="space-y-8">
            {/* Row 1: Image Left, Content Right */}
            <div className="rounded-xl border border-[#1F2735] bg-[#121722]/90 overflow-hidden grid grid-cols-1 md:grid-cols-12 items-center">
              <div className="md:col-span-6 h-64 md:h-80 w-full overflow-hidden border-b md:border-b-0 md:border-r border-[#1F2735] bg-white p-4 flex items-center justify-center">
                <img
                  src="/images/burst-signal.png"
                  alt="Energy plot showing transient burst signal detection"
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="md:col-span-6 p-6 md:p-8 space-y-3">
                <span className="text-[11px] font-mono uppercase tracking-wider text-[#2DD4BF]">
                  RF Lab & Interference Diagnostics
                </span>
                <h3 className="text-lg font-semibold text-[#E6EDF3]">
                  CW Spur Hunting & Burst Inspection
                </h3>
                <p className="text-sm text-[#8B949E] leading-relaxed">
                  Inspect recorded baseband captures in frequency and time
                  simultaneously. Spot narrowband CW spurs, transient bursts,
                  occupied bandwidth shifts, and PAPR spikes with z-score
                  feature attribution.
                </p>
                <div className="pt-1">
                  <Link
                    href="/anomalies"
                    className="text-xs font-mono text-[#2DD4BF] hover:underline"
                  >
                    Explore Anomaly Detection →
                  </Link>
                </div>
              </div>
            </div>

            {/* Row 2: Content Left, Image Right */}
            <div className="rounded-xl border border-[#1F2735] bg-[#121722]/90 overflow-hidden grid grid-cols-1 md:grid-cols-12 items-center">
              <div className="md:col-span-6 p-6 md:p-8 space-y-3 order-2 md:order-1">
                <span className="text-[11px] font-mono uppercase tracking-wider text-[#F59E0B]">
                  Communications & DSP Education
                </span>
                <h3 className="text-lg font-semibold text-[#E6EDF3]">
                  Automatic Modulation Classification Benchmarking
                </h3>
                <p className="text-sm text-[#8B949E] leading-relaxed">
                  Synthesize AM, FM, BPSK, QPSK, 8PSK, 16QAM, and Noise across
                  -20 to 40 dB SNR with deterministic seeds, compare Random
                  Forest vs. RBF SVM, and study accuracy-vs-SNR degradation.
                </p>
                <div className="pt-1">
                  <Link
                    href="/classification"
                    className="text-xs font-mono text-[#F59E0B] hover:underline"
                  >
                    Explore Model Evaluation →
                  </Link>
                </div>
              </div>
              <div className="md:col-span-6 h-64 md:h-80 w-full overflow-hidden border-b md:border-b-0 md:border-l border-[#1F2735] bg-white p-4 flex items-center justify-center order-1 md:order-2">
                <img
                  src="/images/rf-signal-diagram.png"
                  alt="RF signal amplitude and wavelength propagation diagram"
                  className="max-h-full max-w-full object-contain"
                />
              </div>
            </div>
          </div>
        </section>

        {/* Platform Features Grid */}
        <section className="max-w-7xl mx-auto px-6">
          <div className="text-center max-w-2xl mx-auto mb-10 space-y-2">
            <span className="text-xs font-mono uppercase tracking-widest text-[#2DD4BF]">
              Capabilities
            </span>
            <h2 className="text-2xl md:text-3xl font-semibold text-[#E6EDF3]">
              Everything Included in the Workbench
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {FEATURES.map((feat) => (
              <div
                key={feat.title}
                className="rounded-lg border border-[#1F2735] bg-[#121722]/85 p-5 space-y-1.5"
              >
                <h3 className="text-sm font-semibold text-[#E6EDF3]">
                  {feat.title}
                </h3>
                <p className="text-xs text-[#8B949E] leading-relaxed">
                  {feat.detail}
                </p>
              </div>
            ))}
          </div>
        </section>
      </main>

      {/* Structured Footer */}
      <footer className="relative z-10 border-t border-[#1F2735] bg-[#0B0E14]/95 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 py-10 space-y-6">
          <div className="flex flex-col md:flex-row items-center justify-between gap-6">
            <div className="flex items-center gap-3">
              <BrandLogo className="h-6 w-auto text-[#2DD4BF]" />
              <div>
                <span className="text-sm font-semibold text-[#E6EDF3] block">
                  RF Spectrum Intelligence
                </span>
                <span className="text-xs text-[#8B949E]">
                  FastAPI · SciPy · scikit-learn · Neon Postgres & Object
                  Storage
                </span>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-center gap-5 text-xs text-[#8B949E]">
              <Link href="/dashboard" className="hover:text-[#2DD4BF]">
                Dashboard
              </Link>
              <Link href="/analyzer" className="hover:text-[#2DD4BF]">
                Analyzer
              </Link>
              <Link href="/classification" className="hover:text-[#2DD4BF]">
                Classification
              </Link>
              <Link href="/anomalies" className="hover:text-[#2DD4BF]">
                Anomalies
              </Link>
              <Link href="/history" className="hover:text-[#2DD4BF]">
                History
              </Link>
              <Link href="/auth/sign-in" className="hover:text-[#2DD4BF]">
                Sign in
              </Link>
              <Link href="/auth/sign-up" className="hover:text-[#2DD4BF]">
                Create account
              </Link>
            </div>
          </div>

          <div className="pt-4 border-t border-[#1F2735]/80 flex flex-col sm:flex-row items-center justify-between gap-2 text-[11px] text-[#8B949E]">
            <span>
              Estimates, not calibrated measurements · Models trained on
              synthetic IQ data
            </span>
            <span>
              Anomaly = statistically unusual vs. training data, not malicious
              activity
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
