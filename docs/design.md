# Design Plan — RF Spectrum Intelligence Workbench

## 1. Visual Concept
An RF engineer's laboratory workbench inspired by benchtop spectrum analyzers and SDR waterfall displays. The interface stays quiet and dark so that live spectral traces and waterfall heatmaps carry the visual weight.

## 2. Color Palette (6 Named Hex Tokens)
- `Obsidian` (`#0B0E14`): Primary application background.
- `SlatePanel` (`#121722`): Instrument panel and sidebar surface.
- `GridHairline` (`#1F2735`): 1 px structural borders, dividers, and chart gridlines.
- `PhosphorTeal` (`#2DD4BF`): Primary signal trace, active navigation indicator, and primary actions.
- `SignalAmber` (`#F59E0B`): Warnings, low-confidence flags, and secondary comparison trace.
- `AnomalyCoral` (`#FB7185`): Anomaly alerts and threshold breach indicators.
- Text roles: `PrimaryText` (`#E6EDF3`), `MutedSlate` (`#8B949E`).

## 3. Typography
- **UI Sans:** System/Inter sans-serif (`--font-sans`) in sentence case for labels, navigation, and plain-English report prose.
- **Instrument Monospace:** Monospace (`--font-mono`) reserved strictly for numeric instrument readouts (frequencies, dB values, sample counts, timestamps, z-scores) with `tabular-nums`.

## 4. Layout & Hierarchy
- **Persistent Left Rail + Top Status Bar:** Compact navigation across Dashboard, Analyzer, Classification, Anomalies, History, plus a live backend/model status indicator.
- **Hero Pair on `/analyzer/[id]`:** Large interactive **Spectrum/PSD** + **Spectrogram Waterfall** (`Inferno` perceptual colormap, `zmin/zmax` from 5th–99th percentiles) stacked or paired prominently above secondary Waveform/Constellation tabs.
- **Honest Disclaimers:** Always visible in the workbench footer/header: *"Estimates, not calibrated measurements · Models trained on synthetic IQ data · Anomaly ≠ malicious."*
- **Accessibility:** Visible `PhosphorTeal` keyboard focus rings, `prefers-reduced-motion` support, ARIA labels on all charts and interactive controls, and responsive stacking on narrow viewports.
