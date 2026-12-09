export function fmtHz(hz: number): string {
  const abs = Math.abs(hz);
  if (abs >= 1e9) return `${(hz / 1e9).toFixed(3)} GHz`;
  if (abs >= 1e6) return `${(hz / 1e6).toFixed(3)} MHz`;
  if (abs >= 1e3) {
    const val = hz / 1e3;
    return Number.isInteger(val) ? `${val} kHz` : `${val.toFixed(2)} kHz`;
  }
  return `${hz.toFixed(1)} Hz`;
}

export function fmtDb(db: number | null | undefined, unit = "dB"): string {
  if (db === null || db === undefined || Number.isNaN(db)) return "N/A";
  return `${db.toFixed(2)} ${unit}`;
}

export function fmtDuration(seconds: number): string {
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(1)} us`;
  if (seconds < 1) return `${(seconds * 1e3).toFixed(2)} ms`;
  return `${seconds.toFixed(3)} s`;
}

export function fmtPercent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}

export function fmtDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
