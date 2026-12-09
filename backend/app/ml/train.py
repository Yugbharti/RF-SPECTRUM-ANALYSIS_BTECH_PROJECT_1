import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.constants import MODULATION_CLASSES
from app.ml.anomaly import (
    evaluate_anomaly_detector,
    load_anomaly_model,
    save_anomaly_model,
    train_anomaly_detector,
)
from app.ml.classifier import (
    load_model_and_meta,
    save_model_with_metadata,
    train_random_forest,
    train_svm,
)
from app.ml.dataset import build_synthetic_dataset, split_dataset_by_recording
from app.ml.evaluation import (
    evaluate_accuracy_vs_snr,
    evaluate_classifier,
    get_feature_importances,
)
from app.ml.features import FEATURE_NAMES


def write_evaluation_markdown(eval_data: dict[str, Any], output_path: Path) -> None:
    rf = eval_data["models"]["random_forest"]
    svm = eval_data["models"]["svm"]
    snr_rows = eval_data["accuracy_vs_snr"]

    lines: list[str] = [
        "# ML Model Evaluation",
        "",
        f"Generated: `{eval_data['generated_at']}`  ",
        f"Dataset size: **{eval_data['dataset_size']}** synthetic recordings "
        f"(70% train / 15% val / 15% test, grouped by `recording_id`).",
        "",
        "> **Caveat:** Models are trained and evaluated on synthetic IQ signals. "
        "Real-world RF captures with multipath fading, hardware impairments, and "
        "unmodeled interference will perform worse.",
        "",
        "## 1. Model Comparison (Held-out Test Split)",
        "",
        "| Model | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---|---|---|",
        f"| Random Forest | {rf['accuracy']:.4f} | {rf['macro_f1']:.4f} "
        f"| {rf['weighted_f1']:.4f} |",
        f"| SVM (RBF) | {svm['accuracy']:.4f} | {svm['macro_f1']:.4f} | {svm['weighted_f1']:.4f} |",
        "",
        "## 2. Per-Class Metrics (Random Forest)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cls in MODULATION_CLASSES:
        m = rf["per_class"][cls]
        lines.append(
            f"| {cls} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Accuracy vs SNR (Fresh Unseen Test Recordings)",
            "",
            "| SNR (dB) | Random Forest | SVM (RBF) |",
            "|---|---|---|",
        ]
    )
    for row in snr_rows:
        lines.append(f"| {row['snr_db']} | {row['random_forest']:.4f} | {row['svm']:.4f} |")

    anom = eval_data.get("anomaly")
    if anom:
        dr = anom["detection_rates"]
        lines.extend(
            [
                "",
                "## 4. Anomaly Detection (Isolation Forest)",
                "",
                (
                    f"- Held-out normal test signals (SNR >= -5 dB or Noise): "
                    f"**{anom['normal_test_count']}**"
                ),
                f"- False-positive rate (normal signals): **{anom['false_positive_rate']:.4f}**",
                (
                    f"- Detection rate (`cw_spur`, n={anom['samples_per_anomaly_type']}): "
                    f"**{dr['cw_spur']:.4f}**"
                ),
                (
                    f"- Detection rate (`burst`, n={anom['samples_per_anomaly_type']}): "
                    f"**{dr['burst']:.4f}**"
                ),
                (
                    f"- Detection rate (`wideband_jammer`, n={anom['samples_per_anomaly_type']}): "
                    f"**{dr['wideband_jammer']:.4f}**"
                ),
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(samples_per_class: int = 1500, seed: int = 42) -> dict[str, Any]:
    print(f"Generating synthetic dataset ({samples_per_class} per class)...")
    df = build_synthetic_dataset(samples_per_class=samples_per_class, seed=seed)
    train_df, val_df, test_df = split_dataset_by_recording(df, seed=seed)

    x_train = train_df[FEATURE_NAMES].to_numpy()
    y_train = train_df["label"].to_numpy()
    x_val = val_df[FEATURE_NAMES].to_numpy()
    y_val = val_df["label"].to_numpy()
    x_test = test_df[FEATURE_NAMES].to_numpy()
    y_test = test_df["label"].to_numpy()

    print("Training Random Forest...")
    rf_model, rf_params = train_random_forest(x_train, y_train, x_val, y_val, seed=seed)
    rf_eval = evaluate_classifier(rf_model, x_test, y_test)
    save_model_with_metadata(
        rf_model,
        "random_forest",
        dataset_size=len(df),
        metrics=rf_eval,
        extra_meta={"best_params": rf_params},
    )

    print("Training SVM (RBF)...")
    svm_model, svm_params = train_svm(x_train, y_train, x_val, y_val, seed=seed)
    svm_eval = evaluate_classifier(svm_model, x_test, y_test)
    save_model_with_metadata(
        svm_model,
        "svm",
        dataset_size=len(df),
        metrics=svm_eval,
        extra_meta={"best_params": svm_params},
    )

    print("Evaluating Accuracy vs SNR...")
    snr_curve = evaluate_accuracy_vs_snr(
        {"random_forest": rf_model, "svm": svm_model},
        seed=seed + 1000,
    )

    print("Training Isolation Forest anomaly detector...")
    anom_pipe, anom_meta = train_anomaly_detector(train_df, seed=seed)
    save_anomaly_model(anom_pipe, anom_meta)
    anom_eval = evaluate_anomaly_detector(anom_pipe, anom_meta, test_df, seed=seed + 2000)
    load_anomaly_model.cache_clear()

    eval_payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "classes": MODULATION_CLASSES,
        "dataset_size": len(df),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "models": {
            "random_forest": rf_eval,
            "svm": svm_eval,
        },
        "accuracy_vs_snr": snr_curve,
        "feature_importances": get_feature_importances(rf_model),
        "anomaly": anom_eval,
    }

    metrics_path = settings.trained_models_dir / "evaluation_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Clear cache if already loaded
    load_model_and_meta.cache_clear()

    doc_path = settings.base_dir.parent / "docs" / "ml-evaluation.md"
    write_evaluation_markdown(eval_payload, doc_path)
    print(
        f"Done! RF test accuracy: {rf_eval['accuracy']:.4f}, "
        f"SVM test accuracy: {svm_eval['accuracy']:.4f}"
    )
    return eval_payload


if __name__ == "__main__":
    run_training()
