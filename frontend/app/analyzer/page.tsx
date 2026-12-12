"use client";

import { useEffect, useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { AppShell } from "@/components/common/AppShell";
import { Panel } from "@/components/common/Panel";
import { EmptyState, ErrorState, Spinner } from "@/components/common/States";
import { fmtHz } from "@/lib/formatters";
import {
  ApiError,
  generateSignal,
  getRadioMLDemoInfo,
  listSamples,
  loadRadioMLTestWindow,
  loadSample,
  uploadSignal,
} from "@/services/api";
import type {
  AnomalyExtra,
  GeneratorProfile,
  ModulationType,
  RadioMLDemoInfo,
  SampleInfo,
} from "@/types/api";

const TEXTBOOK_MODULATIONS: ModulationType[] = [
  "AM",
  "FM",
  "BPSK",
  "QPSK",
  "8PSK",
  "16QAM",
  "Noise",
];

const RADIOML_MODULATIONS: ModulationType[] = [
  "8PSK",
  "AM-DSB",
  "AM-SSB",
  "BPSK",
  "CPFSK",
  "GFSK",
  "PAM4",
  "QAM16",
  "QAM64",
  "QPSK",
  "WBFM",
];

const ANOMALY_OPTIONS: { value: AnomalyExtra; label: string }[] = [
  { value: "none", label: "None (clean)" },
  { value: "cw_spur", label: "CW spur (+10-25 dB tone)" },
  { value: "burst", label: "Transient power burst" },
  { value: "wideband_jammer", label: "Wideband Gaussian jammer" },
];

export default function AnalyzerInputPage() {
  const router = useRouter();
  const [tab, setTab] = useState<"upload" | "samples" | "generate">("generate");

  // Upload state
  const [file, setFile] = useState<File | null>(null);
  const [uploadFs, setUploadFs] = useState("1000000");
  const [uploadCf, setUploadCf] = useState("");
  const [uploadName, setUploadName] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Samples state
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [loadingSampleName, setLoadingSampleName] = useState<string | null>(
    null,
  );

  // Generator state
  const [profile, setProfile] = useState<GeneratorProfile>("radioml_like");
  const [modulation, setModulation] = useState<ModulationType>("QPSK");
  const [snrDb, setSnrDb] = useState("12");
  const [numSamples, setNumSamples] = useState("4096");
  const [genFs, setGenFs] = useState("200000");
  const [seed, setSeed] = useState("42");
  const [extra, setExtra] = useState<AnomalyExtra>("none");
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [rmlInfo, setRmlInfo] = useState<RadioMLDemoInfo | null>(null);
  const [rmlMod, setRmlMod] = useState("QPSK");
  const [rmlSnr, setRmlSnr] = useState(18);
  const [rmlLoading, setRmlLoading] = useState(false);

  const availableMods =
    profile === "radioml_like" ? RADIOML_MODULATIONS : TEXTBOOK_MODULATIONS;

  function handleProfileChange(next: GeneratorProfile) {
    setProfile(next);
    if (next === "radioml_like") {
      if (!RADIOML_MODULATIONS.includes(modulation)) setModulation("QPSK");
      setGenFs("200000");
      setNumSamples("4096");
    } else {
      if (!TEXTBOOK_MODULATIONS.includes(modulation)) setModulation("QPSK");
      setGenFs("1000000");
      setNumSamples("16384");
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    listSamples(controller.signal)
      .then((res) => {
        setSamples(res);
        setSamplesError(null);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setSamplesError(
          err instanceof Error ? err.message : "Failed to load samples.",
        );
      })
      .finally(() => setSamplesLoading(false));
    getRadioMLDemoInfo(controller.signal)
      .then(setRmlInfo)
      .catch(() => {});
    return () => controller.abort();
  }, []);

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (!file) {
      setUploadError("Select an IQ file (.npy, .npz, .csv, .complex64).");
      return;
    }
    setUploading(true);
    setUploadError(null);
    try {
      const fs = uploadFs.trim() ? Number(uploadFs) : null;
      const cf = uploadCf.trim() ? Number(uploadCf) : null;
      const meta = await uploadSignal(file, fs, cf, uploadName);
      router.push(`/analyzer/${meta.id}`);
    } catch (err: unknown) {
      setUploadError(
        err instanceof ApiError
          ? err.message
          : "Upload failed. Check file format and sample rate.",
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleLoadSample(name: string) {
    setLoadingSampleName(name);
    setSamplesError(null);
    try {
      const meta = await loadSample(name);
      router.push(`/analyzer/${meta.id}`);
    } catch (err: unknown) {
      setSamplesError(
        err instanceof ApiError ? err.message : "Failed to load sample.",
      );
      setLoadingSampleName(null);
    }
  }

  async function handleGenerate(e: FormEvent) {
    e.preventDefault();
    setGenerating(true);
    setGenError(null);
    try {
      const meta = await generateSignal({
        profile,
        modulation,
        snr_db: Number(snrDb),
        num_samples: Number(numSamples),
        sample_rate_hz: Number(genFs),
        seed: seed.trim() ? Number(seed) : null,
        extra,
      });
      router.push(`/analyzer/${meta.id}`);
    } catch (err: unknown) {
      setGenError(
        err instanceof ApiError ? err.message : "Signal generation failed.",
      );
    } finally {
      setGenerating(false);
    }
  }

  return (
    <AppShell>
      <div className="space-y-6">
        <header className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1F2735] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#E6EDF3]">
              Signal Input & Generator
            </h1>
            <p className="text-sm text-[#8B949E] mt-1">
              Upload an IQ capture, load a built-in sample, or synthesize a test
              signal.
            </p>
          </div>
          <div className="flex gap-1 bg-[#121722] p-1 rounded border border-[#1F2735]">
            {(
              [
                { id: "generate", label: "Generate" },
                { id: "samples", label: "Built-in Samples" },
                { id: "upload", label: "Upload IQ" },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`px-3 py-1.5 rounded text-xs font-medium focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] ${
                  tab === item.id
                    ? "bg-[#2DD4BF]/15 text-[#2DD4BF] border border-[#2DD4BF]/40"
                    : "text-[#8B949E] hover:text-[#E6EDF3]"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </header>

        {tab === "generate" && (
          <Panel
            title="Synthetic IQ Generator"
            subtitle="Deterministic complex64 baseband synthesis with optional anomaly injection"
          >
            <form
              onSubmit={handleGenerate}
              className="grid grid-cols-1 md:grid-cols-3 gap-4"
            >
              <label className="block space-y-1.5 text-xs md:col-span-3">
                <span className="text-[#8B949E]">Simulator Profile</span>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                  {(
                    [
                      {
                        id: "radioml_like",
                        title: "RadioML-like (Default)",
                        desc: "11 RadioML classes, GNU Radio channel impairments (CFO, SRO, Rician fading), 200 kHz.",
                      },
                      {
                        id: "textbook",
                        title: "Textbook (Legacy)",
                        desc: "7 clean AWGN classes (incl. Noise) matched to legacy synthetic baseline.",
                      },
                    ] as const
                  ).map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => handleProfileChange(p.id)}
                      className={`text-left p-2.5 rounded border text-xs transition ${
                        profile === p.id
                          ? "border-[#2DD4BF]/60 bg-[#2DD4BF]/10 text-[#E6EDF3]"
                          : "border-[#1F2735] bg-[#0B0E14] text-[#8B949E] hover:text-[#E6EDF3]"
                      }`}
                    >
                      <div className="font-medium text-[#E6EDF3]">{p.title}</div>
                      <div className="text-[11px] text-[#8B949E] mt-0.5">{p.desc}</div>
                    </button>
                  ))}
                </div>
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">Modulation Class</span>
                <select
                  value={modulation}
                  onChange={(e) =>
                    setModulation(e.target.value as ModulationType)
                  }
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  {availableMods.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">SNR (dB, -20 to 40)</span>
                <input
                  type="number"
                  step="0.5"
                  min={-20}
                  max={40}
                  value={snrDb}
                  onChange={(e) => setSnrDb(e.target.value)}
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                />
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">Samples (1024 - 1048576)</span>
                <select
                  value={numSamples}
                  onChange={(e) => setNumSamples(e.target.value)}
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  <option value="4096">4,096</option>
                  <option value="8192">8,192</option>
                  <option value="16384">16,384</option>
                  <option value="32768">32,768</option>
                  <option value="65536">65,536</option>
                </select>
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">Sample Rate (Hz)</span>
                <input
                  type="number"
                  min={1000}
                  step="1000"
                  value={genFs}
                  onChange={(e) => setGenFs(e.target.value)}
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                />
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">Random Seed (optional)</span>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                  placeholder="Random"
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                />
              </label>

              <label className="block space-y-1.5 text-xs">
                <span className="text-[#8B949E]">Anomaly Injection</span>
                <select
                  value={extra}
                  onChange={(e) => setExtra(e.target.value as AnomalyExtra)}
                  className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  {ANOMALY_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="md:col-span-3 flex items-center justify-between pt-2">
                {genError ? (
                  <p className="text-xs text-[#FB7185]">{genError}</p>
                ) : (
                  <span className="text-xs text-[#8B949E]">
                    Signal opens directly in the Spectrum & Waterfall Workbench.
                  </span>
                )}
                <button
                  type="submit"
                  disabled={generating}
                  className="px-4 py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-sm font-semibold hover:opacity-90 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  {generating ? "Generating..." : "Generate & Open"}
                </button>
              </div>
            </form>
          </Panel>
        )}

        {tab === "samples" && (
          <Panel
            title="Built-in Sample Library"
            subtitle="Pre-generated captures across .npy, .npz, .csv, and .complex64"
          >
            {samplesLoading ? (
              <Spinner label="Loading built-in samples..." />
            ) : samplesError ? (
              <ErrorState message={samplesError} />
            ) : samples.length === 0 ? (
              <EmptyState
                title="No built-in samples found"
                message="Run `make samples` in the backend to generate the sample library."
              />
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {samples.map((s) => (
                  <div
                    key={s.name}
                    className="border border-[#1F2735] bg-[#0B0E14] rounded p-3.5 flex items-start justify-between gap-3"
                  >
                    <div className="space-y-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-medium text-[#E6EDF3] truncate">
                          {s.name}
                        </span>
                        <span className="px-1.5 py-0.5 text-[10px] font-mono uppercase rounded bg-[#1F2735] text-[#2DD4BF]">
                          .{s.file_format}
                        </span>
                      </div>
                      <p className="text-xs text-[#8B949E]">{s.description}</p>
                      <p className="text-[11px] font-mono text-[#8B949E]">
                        {s.num_samples.toLocaleString()} samples ·{" "}
                        {fmtHz(s.sample_rate_hz)} · Label: {s.true_label}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={loadingSampleName === s.name}
                      onClick={() => handleLoadSample(s.name)}
                      className="shrink-0 px-3 py-1.5 rounded border border-[#2DD4BF]/50 text-[#2DD4BF] text-xs font-medium hover:bg-[#2DD4BF]/10 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                    >
                      {loadingSampleName === s.name ? "Loading..." : "Open"}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </Panel>
        )}

        {rmlInfo?.available && tab === "samples" && (
          <Panel
            title="Load Real RadioML 2016.10A Held-Out Test Window"
            subtitle="Reads directly from local held-out test split (ground truth shown separately in Analyzer)"
          >
            <div className="flex flex-wrap items-end gap-3">
              <label className="block space-y-1 text-xs">
                <span className="text-[#8B949E]">Class</span>
                <select
                  value={rmlMod}
                  onChange={(e) => setRmlMod(e.target.value)}
                  className="rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-xs text-[#E6EDF3]"
                >
                  {rmlInfo.classes.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block space-y-1 text-xs">
                <span className="text-[#8B949E]">SNR (dB)</span>
                <select
                  value={rmlSnr}
                  onChange={(e) => setRmlSnr(Number(e.target.value))}
                  className="rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-xs font-mono text-[#E6EDF3]"
                >
                  {rmlInfo.snrs.map((s) => (
                    <option key={s} value={s}>
                      {s} dB
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                disabled={rmlLoading}
                onClick={async () => {
                  setRmlLoading(true);
                  try {
                    const meta = await loadRadioMLTestWindow(rmlMod, rmlSnr);
                    router.push(`/analyzer/${meta.id}`);
                  } finally {
                    setRmlLoading(false);
                  }
                }}
                className="px-4 py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-xs font-semibold hover:bg-[#2DD4BF]/90 disabled:opacity-50"
              >
                {rmlLoading ? "Loading..." : "Load Real Test Window"}
              </button>
            </div>
          </Panel>
        )}

        {tab === "upload" && (
          <Panel
            title="Upload IQ Recording"
            subtitle="Supported: .npy, .npz, .csv (I,Q), .complex64 (max 100 MB, min 1,024 samples)"
          >
            <form onSubmit={handleUpload} className="space-y-4">
              <div className="border border-dashed border-[#1F2735] rounded-md p-6 bg-[#0B0E14] text-center space-y-2">
                <input
                  type="file"
                  accept=".npy,.npz,.csv,.complex64"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  aria-label="Select IQ signal file"
                  className="block mx-auto text-xs text-[#8B949E] file:mr-4 file:py-2 file:px-3 file:rounded file:border file:border-[#1F2735] file:text-xs file:font-medium file:bg-[#121722] file:text-[#E6EDF3] hover:file:border-[#2DD4BF]"
                />
                {file && (
                  <p className="text-xs font-mono text-[#2DD4BF]">
                    Selected: {file.name} ({(file.size / 1024).toFixed(1)} KB)
                  </p>
                )}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <label className="block space-y-1.5 text-xs">
                  <span className="text-[#8B949E]">
                    Sample Rate (Hz, required unless in .npz)
                  </span>
                  <input
                    type="number"
                    min={1}
                    value={uploadFs}
                    onChange={(e) => setUploadFs(e.target.value)}
                    className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                  />
                </label>

                <label className="block space-y-1.5 text-xs">
                  <span className="text-[#8B949E]">
                    Center Frequency (Hz, optional)
                  </span>
                  <input
                    type="number"
                    value={uploadCf}
                    onChange={(e) => setUploadCf(e.target.value)}
                    placeholder="Baseband (optional)"
                    className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm font-mono text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                  />
                </label>

                <label className="block space-y-1.5 text-xs">
                  <span className="text-[#8B949E]">Display Name (optional)</span>
                  <input
                    type="text"
                    value={uploadName}
                    onChange={(e) => setUploadName(e.target.value)}
                    placeholder="Defaults to filename"
                    className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                  />
                </label>
              </div>

              {uploadError && <ErrorState message={uploadError} />}

              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={uploading}
                  className="px-4 py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-sm font-semibold hover:opacity-90 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
                >
                  {uploading ? "Uploading..." : "Upload & Analyze"}
                </button>
              </div>
            </form>
          </Panel>
        )}
      </div>
    </AppShell>
  );
}
