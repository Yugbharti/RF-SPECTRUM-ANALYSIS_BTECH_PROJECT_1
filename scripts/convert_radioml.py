"""Offline one-time converter for DeepSig RadioML 2016.10A (.tar.bz2 -> .npz + DATASET_CARD.json).

Pickle loading is strictly isolated to this offline script per dataset_retrain.md Rule 6.
The FastAPI application never loads pickle files.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import tarfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "backend" / "datasets" / "raw"
OUT_DIR = ROOT / "backend" / "datasets" / "radioml2016a"
ARCHIVE_PATH = RAW_DIR / "RML2016.10a.tar.bz2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def find_or_extract_pickle() -> Path:
    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(f"Missing archive: {ARCHIVE_PATH}")

    existing_pkl = list(RAW_DIR.glob("*.pkl"))
    if existing_pkl:
        return existing_pkl[0]

    print(f"Extracting {ARCHIVE_PATH.name}...")
    with tarfile.open(ARCHIVE_PATH, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".pkl")]
        if not members:
            raise RuntimeError("No .pkl file found inside RML2016.10a.tar.bz2")
        target = members[0]
        target_name = Path(target.name).name
        dest = RAW_DIR / target_name
        with tar.extractfile(target) as src, dest.open("wb") as dst:
            assert src is not None
            dst.write(src.read())
    return dest


def convert() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_size = ARCHIVE_PATH.stat().st_size
    archive_sha256 = sha256_file(ARCHIVE_PATH)
    pkl_path = find_or_extract_pickle()

    print(f"Loading pickle {pkl_path.name} (latin1)...")
    with pkl_path.open("rb") as f:
        data: dict[tuple[str, int], np.ndarray] = pickle.load(f, encoding="latin1")  # noqa: S301

    keys = sorted(data.keys(), key=lambda k: (str(k[0]), int(k[1])))
    classes = sorted({str(mod) for mod, _ in keys})
    snrs = sorted({int(snr) for _, snr in keys})

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    snr_chunks: list[np.ndarray] = []
    cell_counts: dict[str, int] = {}

    for mod, snr in keys:
        arr = np.asarray(data[(mod, snr)], dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != 2:
            raise ValueError(f"Unexpected array shape for ({mod}, {snr}): {arr.shape}")
        iq = (arr[:, 0, :] + 1j * arr[:, 1, :]).astype(np.complex64)
        n = iq.shape[0]
        x_chunks.append(iq)
        y_chunks.append(np.full(n, str(mod), dtype=object))
        snr_chunks.append(np.full(n, int(snr), dtype=np.int32))
        cell_counts[f"{mod}|{snr}"] = n

    x_all = np.vstack(x_chunks).astype(np.complex64)
    y_all = np.concatenate(y_chunks).astype(str)
    snr_all = np.concatenate(snr_chunks).astype(np.int32)
    row_id = np.arange(len(x_all), dtype=np.int32)

    nan_inf_count = int(np.sum(~np.isfinite(x_all.real) | ~np.isfinite(x_all.imag)))
    stds = np.std(np.abs(x_all), axis=1)
    constant_count = int(np.sum(stds == 0.0))

    # Fast hash-based duplicate check across windows
    seen_hashes: set[bytes] = set()
    dup_count = 0
    for row in x_all:
        h = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
        if h in seen_hashes:
            dup_count += 1
        else:
            seen_hashes.add(h)

    per_class_counts = {c: int(v) for c, v in sorted(Counter(y_all.tolist()).items())}
    per_snr_counts = {str(s): int(v) for s, v in sorted(Counter(snr_all.tolist()).items())}

    npz_path = OUT_DIR / "radioml2016a.npz"
    print(f"Saving converted arrays to {npz_path}...")
    np.savez(npz_path, X=x_all, y=y_all, snr=snr_all, row_id=row_id)

    card = {
        "name": "DeepSig RadioML 2016.10A",
        "version": "2016.10a",
        "source_url": "https://www.deepsig.ai/datasets/",
        "archive_url": "https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2",
        "retrieved_at": datetime.now(UTC).isoformat(),
        "archive_filename": ARCHIVE_PATH.name,
        "archive_size_bytes": archive_size,
        "archive_sha256": archive_sha256,
        "converted_file": "radioml2016a.npz",
        "license": "CC BY-NC-SA 4.0",
        "citation": (
            "T. J. O'Shea and N. E. West, 'Radio machine learning dataset generation with GNU Radio,' "
            "in Proc. 6th GNU Radio Conference (GRCon16), 2016."
        ),
        "num_examples": int(len(x_all)),
        "window_length": int(x_all.shape[1]),
        "dtype": str(x_all.dtype),
        "num_classes": len(classes),
        "classes": classes,
        "snr_levels_db": snrs,
        "per_class_counts": per_class_counts,
        "per_snr_counts": per_snr_counts,
        "examples_per_mod_snr_cell": sorted(set(cell_counts.values())),
        "quality_checks": {
            "nan_or_inf_windows": nan_inf_count,
            "constant_windows": constant_count,
            "exact_duplicate_windows": dup_count,
        },
        "leakage_note": (
            "RadioML 2016.10A does not provide recording IDs. Adjacent 128-sample windows may originate "
            "from the same synthetic GNU Radio stream; stratified window-level splits may yield optimistic accuracy."
        ),
    }
    card_path = OUT_DIR / "DATASET_CARD.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"Wrote {card_path}")
    print(f"Total examples: {len(x_all)}, window length: {x_all.shape[1]}, classes ({len(classes)}): {classes}")
    print(f"SNRs ({len(snrs)}): {snrs}")
    print(f"Quality: nan_inf={nan_inf_count}, constant={constant_count}, duplicates={dup_count}")


if __name__ == "__main__":
    convert()
