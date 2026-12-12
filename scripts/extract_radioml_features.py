"""Extract 29 features for all 220,000 RadioML 2016.10A windows in parallel and save splits + Parquet cache."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.features import FEATURE_NAMES, extract_features  # noqa: E402

DATA_DIR = BACKEND_DIR / "datasets" / "radioml2016a"
NPZ_PATH = DATA_DIR / "radioml2016a.npz"
SPLITS_PATH = DATA_DIR / "splits.json"
PARQUET_PATH = DATA_DIR / "features_radioml2016a.parquet"


def _extract_batch(batch: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(w, fs=1.0) for w in batch])


def build_splits_and_features(seed: int = 42) -> None:
    print(f"Loading {NPZ_PATH}...")
    npz = np.load(NPZ_PATH, allow_pickle=False)
    x_iq = npz["X"]
    y = npz["y"]
    snr = npz["snr"]
    row_id = npz["row_id"]

    n = len(x_iq)
    strat_key = np.array([f"{lbl}|{s}" for lbl, s in zip(y, snr, strict=True)])

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(row_id, strat_key))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(sss2.split(row_id[temp_idx], strat_key[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == n

    split_col = np.empty(n, dtype=object)
    split_col[train_idx] = "train"
    split_col[val_idx] = "val"
    split_col[test_idx] = "test"

    splits_payload = {
        "seed": seed,
        "total": int(n),
        "counts": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }
    SPLITS_PATH.write_text(json.dumps(splits_payload), encoding="utf-8")
    print(f"Saved {SPLITS_PATH} (train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)})")

    print(f"Extracting {len(FEATURE_NAMES)} features for {n} windows in parallel...")
    t0 = time.perf_counter()
    batch_size = 2000
    batches = [x_iq[i : i + batch_size] for i in range(0, n, batch_size)]
    feat_batches = Parallel(n_jobs=-1, backend="loky")(delayed(_extract_batch)(b) for b in batches)
    feat_matrix = np.vstack(feat_batches)
    elapsed = time.perf_counter() - t0
    print(f"Feature extraction completed in {elapsed:.2f} s ({n / elapsed:.0f} windows/s)")

    assert feat_matrix.shape == (n, len(FEATURE_NAMES))
    assert np.all(np.isfinite(feat_matrix))

    df = pd.DataFrame(feat_matrix, columns=FEATURE_NAMES)
    df["label"] = y
    df["snr"] = snr.astype(np.int32)
    df["split"] = split_col
    df["row_id"] = row_id.astype(np.int32)

    df.to_parquet(PARQUET_PATH, index=False)
    print(f"Saved Parquet cache to {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    build_splits_and_features()
