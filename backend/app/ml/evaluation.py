from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from app.core.constants import MODULATION_CLASSES
from app.dsp.generators import generate
from app.ml.features import FEATURE_NAMES, extract_features


def evaluate_classifier(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Compute overall accuracy, per-class metrics, and raw/normalized confusion matrix."""
    y_pred = model.predict(x_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report = classification_report(
        y_test,
        y_pred,
        labels=MODULATION_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in MODULATION_CLASSES
    }

    cm_raw = confusion_matrix(y_test, y_pred, labels=MODULATION_CLASSES)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=np.float64),
        where=row_sums != 0,
    )

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": [[round(float(v), 4) for v in row] for row in cm_norm],
    }


def evaluate_accuracy_vs_snr(
    models: dict[str, Any],
    snr_bins: list[int] | None = None,
    recordings_per_class: int = 80,
    seed: int = 9001,
) -> list[dict[str, Any]]:
    """
    Evaluate classification accuracy across fixed SNR bins on fresh unseen recordings.
    Excludes the Noise class since Noise has no SNR parameter.
    """
    bins = snr_bins or [-10, -5, 0, 5, 10, 20]
    rng = np.random.default_rng(seed)
    eval_classes = [c for c in MODULATION_CLASSES if c != "Noise"]
    fs_choices = [500_000.0, 1_000_000.0, 1_500_000.0, 2_000_000.0]

    results: list[dict[str, Any]] = []
    for snr in bins:
        x_list: list[np.ndarray] = []
        y_list: list[str] = []
        for cls in eval_classes:
            for _ in range(recordings_per_class):
                rec_seed = int(rng.integers(0, 2**31 - 1))
                fs = float(rng.choice(fs_choices))
                iq, _ = generate(
                    modulation=cls,
                    snr_db=float(snr),
                    num_samples=4096,
                    sample_rate_hz=fs,
                    seed=rec_seed,
                    extra="none",
                )
                x_list.append(extract_features(iq, fs=fs))
                y_list.append(cls)

        x_bin = np.vstack(x_list)
        y_bin = np.array(y_list)
        entry: dict[str, Any] = {"snr_db": snr}
        for name, model in models.items():
            entry[name] = round(float(accuracy_score(y_bin, model.predict(x_bin))), 4)
        results.append(entry)

    return results


def get_feature_importances(rf_model: Any) -> list[dict[str, float | str]]:
    if not hasattr(rf_model, "feature_importances_"):
        return []
    pairs = sorted(
        zip(FEATURE_NAMES, rf_model.feature_importances_, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs]
