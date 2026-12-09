import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import settings
from app.dsp.generators import generate


def build_samples(output_dir: Path | None = None) -> list[dict[str, Any]]:
    """Generate 10 built-in sample IQ files across all supported formats and classes."""
    target_dir = output_dir or settings.samples_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        {
            "name": "am_broadcast_15db",
            "modulation": "AM",
            "snr_db": 15.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 101,
            "extra": "none",
            "file_format": "npy",
            "description": "Amplitude-modulated multi-tone signal at 15 dB SNR (.npy).",
        },
        {
            "name": "fm_wideband_18db",
            "modulation": "FM",
            "snr_db": 18.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": 98_500_000.0,
            "seed": 102,
            "extra": "none",
            "file_format": "npz",
            "description": "Frequency-modulated signal at 18 dB SNR with center frequency (.npz).",
        },
        {
            "name": "bpsk_clean_14db",
            "modulation": "BPSK",
            "snr_db": 14.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 103,
            "extra": "none",
            "file_format": "npy",
            "description": "RRC-shaped BPSK signal at 14 dB SNR (.npy).",
        },
        {
            "name": "qpsk_moderate_10db",
            "modulation": "QPSK",
            "snr_db": 10.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": 433_920_000.0,
            "seed": 104,
            "extra": "none",
            "file_format": "complex64",
            "description": (
                "RRC-shaped QPSK signal at 10 dB SNR in raw interleaved float32 (.complex64)."
            ),
        },
        {
            "name": "8psk_12db",
            "modulation": "8PSK",
            "snr_db": 12.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_500_000.0,
            "center_freq_hz": None,
            "seed": 105,
            "extra": "none",
            "file_format": "npy",
            "description": "8PSK constellation at 12 dB SNR, 1.5 MHz sample rate (.npy).",
        },
        {
            "name": "16qam_high_20db",
            "modulation": "16QAM",
            "snr_db": 20.0,
            "num_samples": 16384,
            "sample_rate_hz": 2_000_000.0,
            "center_freq_hz": None,
            "seed": 106,
            "extra": "none",
            "file_format": "npy",
            "description": "16QAM signal at 20 dB SNR, 2 MHz sample rate (.npy).",
        },
        {
            "name": "qpsk_low_snr_0db",
            "modulation": "QPSK",
            "snr_db": 0.0,
            "num_samples": 8192,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 107,
            "extra": "none",
            "file_format": "csv",
            "description": "Low-SNR QPSK signal at 0 dB SNR in CSV I/Q format (.csv).",
        },
        {
            "name": "awgn_noise_baseline",
            "modulation": "Noise",
            "snr_db": 0.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 108,
            "extra": "none",
            "file_format": "npy",
            "description": "Complex white Gaussian noise baseline (.npy).",
        },
        {
            "name": "bpsk_cw_spur_anomaly",
            "modulation": "BPSK",
            "snr_db": 12.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 109,
            "extra": "cw_spur",
            "file_format": "npy",
            "description": "BPSK signal with an injected strong CW spur anomaly (.npy).",
        },
        {
            "name": "fm_burst_anomaly",
            "modulation": "FM",
            "snr_db": 12.0,
            "num_samples": 16384,
            "sample_rate_hz": 1_000_000.0,
            "center_freq_hz": None,
            "seed": 110,
            "extra": "burst",
            "file_format": "npy",
            "description": "FM signal with an injected high-power transient burst anomaly (.npy).",
        },
    ]

    manifest: list[dict[str, Any]] = []
    for spec in specs:
        iq, _ = generate(
            modulation=spec["modulation"],
            snr_db=spec["snr_db"],
            num_samples=spec["num_samples"],
            sample_rate_hz=spec["sample_rate_hz"],
            seed=spec["seed"],
            extra=spec["extra"],
        )
        fmt = spec["file_format"]
        filename = f"{spec['name']}.{fmt}"
        path = target_dir / filename

        if fmt == "npy":
            np.save(path, iq.astype(np.complex64), allow_pickle=False)
        elif fmt == "npz":
            kwargs: dict[str, Any] = {
                "iq": iq.astype(np.complex64),
                "fs": np.array(spec["sample_rate_hz"], dtype=np.float64),
            }
            if spec["center_freq_hz"] is not None:
                kwargs["center_freq"] = np.array(spec["center_freq_hz"], dtype=np.float64)
            np.savez(path, **kwargs)
        elif fmt == "csv":
            df = pd.DataFrame({"i": iq.real.astype(np.float32), "q": iq.imag.astype(np.float32)})
            df.to_csv(path, index=False)
        elif fmt == "complex64":
            iq.astype(np.complex64).tofile(path)
        else:
            raise ValueError(f"Unsupported sample format: {fmt}")

        manifest.append(
            {
                "name": spec["name"],
                "filename": filename,
                "file_format": fmt,
                "sample_rate_hz": spec["sample_rate_hz"],
                "center_freq_hz": spec["center_freq_hz"],
                "num_samples": spec["num_samples"],
                "true_label": spec["modulation"],
                "description": spec["description"],
            }
        )

    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    entries = build_samples()
    print(f"Generated {len(entries)} sample files in {settings.samples_dir}")
