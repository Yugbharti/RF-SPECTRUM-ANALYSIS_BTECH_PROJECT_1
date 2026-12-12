"""Step 4: Calibrate `radioml_like` generator parameters using TRAIN and VALIDATION splits ONLY.

Rule 1 & Rule 2 compliance:
- Never reads `split == "test"`.
- Never uses the RadioML-trained classifier in the optimization objective.
- Objective is strictly mean KS feature-distribution distance across all 11 classes.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.dsp.generators_radioml import generate_radioml_like, get_radioml_classes  # noqa: E402
from app.ml.features import FEATURE_NAMES, extract_features  # noqa: E402

PARQUET_PATH = BACKEND_DIR / "datasets" / "radioml2016a" / "features_radioml2016a.parquet"
PROFILE_OUT = BACKEND_DIR / "app" / "dsp" / "radioml_profile.json"


def _eval_ks_distance(
    real_df: pd.DataFrame,
    params: dict[str, Any],
    snrs: tuple[int, ...] = (0, 10, 18),
    n_per_cell: int = 80,
    seed: int = 2026,
) -> float:
    classes = get_radioml_classes()
    rng = np.random.default_rng(seed)
    ks_all: list[float] = []

    for cls in classes:
        real_c = real_df[real_df["label"] == cls]
        gen_feats: list[np.ndarray] = []
        for s in snrs:
            for _ in range(n_per_cell):
                iq, _ = generate_radioml_like(
                    cls,
                    snr_db=float(s),
                    seed=int(rng.integers(0, 2**31 - 1)),
                    num_samples=128,
                    profile_override=params,
                )
                gen_feats.append(extract_features(iq, fs=1.0))
        g_mat = np.vstack(gen_feats)
        r_sample = real_c.sample(n=min(len(g_mat), len(real_c)), random_state=seed)[FEATURE_NAMES].to_numpy()
        for j in range(len(FEATURE_NAMES)):
            ks_all.append(float(ks_2samp(r_sample[:, j], g_mat[:, j]).statistic))

    return round(float(np.mean(ks_all)), 5)


def calibrate() -> None:
    df_all = pd.read_parquet(PARQUET_PATH)
    # STRICT GUARD: only train and val splits are ever loaded here
    snrs = (0, 10, 18)
    train_df = df_all[(df_all["split"] == "train") & (df_all["snr"].isin(snrs))].copy()
    val_df = df_all[(df_all["split"] == "val") & (df_all["snr"].isin(snrs))].copy()

    candidates: list[dict[str, Any]] = []
    for wbfm_scale in (0.20, 0.35, 0.55):
        for amssb_scale in (0.05, 0.15):
            for cfo_max in (250.0, 500.0):
                for snr_off in (-2.0, 0.0):
                    candidates.append(
                        {
                            "wbfm_dev_scale": wbfm_scale,
                            "amssb_scale": amssb_scale,
                            "cfo_max_hz": cfo_max,
                            "snr_offset_db": snr_off,
                            "am_mod_index": 0.8,
                            "speech_pause_prob": 0.35,
                            "rician_k": 4.0,
                            "fading_enabled": True,
                        }
                    )

    print(f"Searching {len(candidates)} candidate profiles on TRAIN split (objective: mean KS)...")
    t0 = time.perf_counter()
    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, cand in enumerate(candidates):
        ks = _eval_ks_distance(train_df, cand, snrs=snrs, n_per_cell=60, seed=1000 + idx)
        scored.append((ks, cand))
        print(f"  [{idx+1:02d}/{len(candidates)}] train_mean_ks={ks:.5f} | {cand}")

    scored.sort(key=lambda x: x[0])
    top3 = scored[:3]
    print("Selecting best finalist on VALIDATION split...")
    best_val_ks = 999.0
    best_params: dict[str, Any] = {}
    for idx, (tr_ks, cand) in enumerate(top3):
        val_ks = _eval_ks_distance(val_df, cand, snrs=snrs, n_per_cell=100, seed=5000 + idx)
        print(f"  Finalist {idx+1}: train_ks={tr_ks:.5f}, val_ks={val_ks:.5f}")
        if val_ks < best_val_ks:
            best_val_ks = val_ks
            best_params = cand

    payload = {
        "calibrated_at": datetime.now(UTC).isoformat(),
        "splits_used": ["train", "val"],
        "test_split_used": False,
        "objective": "mean_ks_across_29_features_and_11_classes",
        "validation_mean_ks": best_val_ks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "params": {
            "sample_rate_hz": 200_000.0,
            "sps": 8,
            "excess_bw": 0.35,
            "gfsk_sensitivity": 0.1,
            "cpfsk_k": 0.5,
            "wbfm_max_dev_hz": 75_000.0,
            **best_params,
        },
    }
    PROFILE_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved calibrated profile to {PROFILE_OUT} (val_mean_ks={best_val_ks:.5f})")


if __name__ == "__main__":
    calibrate()
