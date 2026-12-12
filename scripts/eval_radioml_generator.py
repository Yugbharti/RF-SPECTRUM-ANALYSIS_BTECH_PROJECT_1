"""Step 5: Final evaluation of `radioml_like` generator vs. real RadioML 2016.10A TEST split.

Evaluates:
- Fresh held-out `radioml_like` windows (new seeds, 300/class/SNR across {-10, 0, 10, 18} dB = 13,200 windows).
- Real RadioML `test` split at the exact same SNR levels (6,600 windows).
- Per-class RF accuracy & F1 comparison (generated vs real, plus delta).
- Domain-classifier ROC-AUC (real test vs generated) and after-calibration diagnostic plot.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

from app.dsp.generators_radioml import generate_radioml_like, get_radioml_classes  # noqa: E402
from app.ml.classifier import load_model_and_meta  # noqa: E402
from app.ml.features import FEATURE_NAMES, extract_features  # noqa: E402
from diagnose_generator import diagnose  # noqa: E402

PARQUET_PATH = BACKEND_DIR / "datasets" / "radioml2016a" / "features_radioml2016a.parquet"
MODELS_DIR = BACKEND_DIR / "trained_models"
TABLES_DIR = ROOT / "report" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_final() -> None:
    classes = get_radioml_classes()
    snrs = (-10, 0, 10, 18)
    n_per_cell = 300

    rf_model, _ = load_model_and_meta("random_forest")
    svm_model, _ = load_model_and_meta("svm")

    print(f"Generating {len(classes) * len(snrs) * n_per_cell} fresh radioml_like windows (seed=9999)...")
    rng = np.random.default_rng(9999)
    gen_x: list[np.ndarray] = []
    gen_y: list[str] = []
    gen_snr: list[int] = []
    for cls in classes:
        for s in snrs:
            for _ in range(n_per_cell):
                iq, _ = generate_radioml_like(cls, snr_db=float(s), seed=int(rng.integers(0, 2**31 - 1)), num_samples=128)
                gen_x.append(extract_features(iq, fs=1.0))
                gen_y.append(cls)
                gen_snr.append(s)

    x_gen = np.vstack(gen_x)
    y_gen = np.array(gen_y)
    s_gen = np.array(gen_snr)

    df_all = pd.read_parquet(PARQUET_PATH)
    real_test = df_all[(df_all["split"] == "test") & (df_all["snr"].isin(snrs))].reset_index(drop=True)
    x_real = real_test[FEATURE_NAMES].to_numpy()
    y_real = real_test["label"].to_numpy()
    s_real = real_test["snr"].to_numpy()

    rf_pred_gen = rf_model.predict(x_gen)
    svm_pred_gen = svm_model.predict(x_gen)
    rf_pred_real = rf_model.predict(x_real)
    svm_pred_real = svm_model.predict(x_real)

    gen_acc_rf = round(float(accuracy_score(y_gen, rf_pred_gen)), 4)
    gen_f1_rf = round(float(f1_score(y_gen, rf_pred_gen, average="macro", zero_division=0)), 4)
    gen_acc_svm = round(float(accuracy_score(y_gen, svm_pred_gen)), 4)
    gen_f1_svm = round(float(f1_score(y_gen, svm_pred_gen, average="macro", zero_division=0)), 4)

    real_acc_rf = round(float(accuracy_score(y_real, rf_pred_real)), 4)
    real_f1_rf = round(float(f1_score(y_real, rf_pred_real, average="macro", zero_division=0)), 4)
    real_acc_svm = round(float(accuracy_score(y_real, svm_pred_real)), 4)
    real_f1_svm = round(float(f1_score(y_real, svm_pred_real, average="macro", zero_division=0)), 4)

    print(f"radioml_like RF: acc={gen_acc_rf:.4f}, macro_f1={gen_f1_rf:.4f} | Real Test RF: acc={real_acc_rf:.4f}, macro_f1={real_f1_rf:.4f}")

    rep_gen = classification_report(y_gen, rf_pred_gen, labels=classes, output_dict=True, zero_division=0)
    rep_real = classification_report(y_real, rf_pred_real, labels=classes, output_dict=True, zero_division=0)

    per_class_cmp: list[dict[str, Any]] = []
    for cls in classes:
        g_f1 = round(float(rep_gen[cls]["f1-score"]), 4)
        r_f1 = round(float(rep_real[cls]["f1-score"]), 4)
        g_rec = round(float(rep_gen[cls]["recall"]), 4)
        r_rec = round(float(rep_real[cls]["recall"]), 4)
        per_class_cmp.append(
            {
                "class": cls,
                "radioml_like_recall": g_rec,
                "real_test_recall": r_rec,
                "recall_diff": round(g_rec - r_rec, 4),
                "radioml_like_f1": g_f1,
                "real_test_f1": r_f1,
                "f1_diff": round(g_f1 - r_f1, 4),
            }
        )

    snr_cmp: list[dict[str, Any]] = []
    for s in snrs:
        mg = s_gen == s
        mr = s_real == s
        snr_cmp.append(
            {
                "snr_db": s,
                "radioml_like_rf_acc": round(float(accuracy_score(y_gen[mg], rf_pred_gen[mg])), 4),
                "real_test_rf_acc": round(float(accuracy_score(y_real[mr], rf_pred_real[mr])), 4),
                "radioml_like_svm_acc": round(float(accuracy_score(y_gen[mg], svm_pred_gen[mg])), 4),
                "real_test_svm_acc": round(float(accuracy_score(y_real[mr], svm_pred_real[mr])), 4),
            }
        )

    # Save CSVs
    with (TABLES_DIR / "generator_eval_per_class.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_cmp[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_cmp)

    # Before / After / Real headline table
    eval_metrics = json.loads((MODELS_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
    before = eval_metrics["cross_dataset_test"]
    summary_rows = [
        {"generator_profile": "Textbook Generator (before)", "rf_accuracy": before["accuracy"], "rf_macro_f1": before["macro_f1"], "notes": "1,800 windows, 6 classes, 0/10/18 dB"},
        {"generator_profile": "RadioML-like Generator (after)", "rf_accuracy": gen_acc_rf, "rf_macro_f1": gen_f1_rf, "notes": "13,200 windows, 11 classes, -10/0/10/18 dB"},
        {"generator_profile": "Real RadioML 2016.10A Test (in-domain)", "rf_accuracy": real_acc_rf, "rf_macro_f1": real_f1_rf, "notes": "6,600 real test windows, 11 classes, -10/0/10/18 dB"},
    ]
    with (TABLES_DIR / "generator_eval_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Re-run domain classifier & diagnostics for radioml_like
    diag_after = diagnose(gen_fn=generate_radioml_like, profile_name="radioml_like", snrs=(0, 10, 18), n_per_cell=200, seed=456)

    cm_gen = confusion_matrix(y_gen, rf_pred_gen, labels=classes).tolist()
    payload = {
        "summary_comparison": summary_rows,
        "radioml_like": {"rf_accuracy": gen_acc_rf, "rf_macro_f1": gen_f1_rf, "svm_accuracy": gen_acc_svm, "svm_macro_f1": gen_f1_svm, "confusion_matrix_raw": cm_gen},
        "real_test_same_snrs": {"rf_accuracy": real_acc_rf, "rf_macro_f1": real_f1_rf, "svm_accuracy": real_acc_svm, "svm_macro_f1": real_f1_svm},
        "per_class_comparison": per_class_cmp,
        "snr_comparison": snr_cmp,
        "diagnostics_after": diag_after,
    }
    (MODELS_DIR / "generator_eval_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {MODELS_DIR / 'generator_eval_metrics.json'} and after-calibration diagnostics.")


if __name__ == "__main__":
    evaluate_final()
