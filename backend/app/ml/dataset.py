from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from app.core.config import settings
from app.core.constants import MODULATION_CLASSES
from app.dsp.generators import generate
from app.ml.features import FEATURE_NAMES, extract_features


def build_synthetic_dataset(
    samples_per_class: int = 1500,
    num_samples: int = 4096,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Generate a synthetic feature dataset with >= 1,500 recordings per class.

    Each row has a unique `recording_id`, `label`, `snr_db`, `sample_rate_hz`,
    and the 29 extracted features.
    """
    rng = np.random.default_rng(seed)
    fs_choices = [500_000.0, 1_000_000.0, 1_500_000.0, 2_000_000.0]

    rows: list[dict[str, float | str | int]] = []
    rec_counter = 0

    for label in MODULATION_CLASSES:
        for _ in range(samples_per_class):
            rec_id = f"rec_{rec_counter:06d}"
            rec_seed = int(rng.integers(0, 2**31 - 1))
            fs = float(rng.choice(fs_choices))
            if label == "Noise":
                snr_db = float("nan")
                gen_snr = 0.0
            else:
                snr_db = float(rng.uniform(-10.0, 20.0))
                gen_snr = snr_db

            iq, _ = generate(
                modulation=label,
                snr_db=gen_snr,
                num_samples=num_samples,
                sample_rate_hz=fs,
                seed=rec_seed,
                extra="none",
            )
            feats = extract_features(iq, fs=fs)
            row: dict[str, float | str | int] = {
                "recording_id": rec_id,
                "label": label,
                "snr_db": snr_db,
                "sample_rate_hz": fs,
            }
            for fname, fval in zip(FEATURE_NAMES, feats, strict=True):
                row[fname] = float(fval)
            rows.append(row)
            rec_counter += 1

    df = pd.DataFrame(rows)
    dest = output_path or (settings.base_dir / "datasets" / "features_dataset.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return df


def split_dataset_by_recording(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into 70% train / 15% val / 15% test grouped strictly by `recording_id`
    and stratified by `label`.
    """
    rec_df = df[["recording_id", "label"]].drop_duplicates().reset_index(drop=True)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(rec_df["recording_id"], rec_df["label"]))

    temp_df = rec_df.iloc[temp_idx].reset_index(drop=True)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_df["recording_id"], temp_df["label"]))

    train_ids = set(rec_df.iloc[train_idx]["recording_id"])
    val_ids = set(temp_df.iloc[val_rel_idx]["recording_id"])
    test_ids = set(temp_df.iloc[test_rel_idx]["recording_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_df = df[df["recording_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["recording_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["recording_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, val_df, test_df
