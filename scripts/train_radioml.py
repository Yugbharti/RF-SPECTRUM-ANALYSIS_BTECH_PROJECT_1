"""Train and evaluate Random Forest, RBF SVM, and Isolation Forest on RadioML 2016.10A.

Follows dataset_retrain.md Steps 4, 5, and 6:
- No leakage: hyperparameters tuned on validation only; test split touched once.
- Track A (11 classes) and Track B (6 overlapping project classes).
- Baselines (chance, reduced features, RBF SVM) and ablations (no cumulants, no spectral, no amp/phase).
- Cross-dataset domain-shift test (RadioML -> project synthetic generator).
- Isolation Forest anomaly evaluation: held-out-class novelty AUROC + injected anomalies.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.dsp.generators import generate  # noqa: E402
from app.ml.features import FEATURE_NAMES, extract_features  # noqa: E402

DATA_DIR = BACKEND_DIR / "datasets" / "radioml2016a"
PARQUET_PATH = DATA_DIR / "features_radioml2016a.parquet"
NPZ_PATH = DATA_DIR / "radioml2016a.npz"
CARD_PATH = DATA_DIR / "DATASET_CARD.json"
MODELS_DIR = BACKEND_DIR / "trained_models"

TRACK_B_MAP = {
    "AM": "AM-DSB",
    "FM": "WBFM",
    "BPSK": "BPSK",
    "QPSK": "QPSK",
    "8PSK": "8PSK",
    "16QAM": "QAM16",
}
TRACK_B_CLASSES = sorted(TRACK_B_MAP.values())


def _eval_classifier(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    y_pred = model.predict(x_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in classes
    }

    cm_raw = confusion_matrix(y_test, y_pred, labels=classes)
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


def _tune_rf(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    best_acc = -1.0
    best_model: RandomForestClassifier | None = None
    best_params: dict[str, Any] = {}
    t_start = time.perf_counter()

    for max_depth in (16, 20, 24):
        for min_leaf in (2, 4, 8):
            clf = RandomForestClassifier(
                n_estimators=150,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            )
            clf.fit(x_train, y_train)
            val_acc = float(accuracy_score(y_val, clf.predict(x_val)))
            print(f"  RF depth={max_depth}, min_leaf={min_leaf} -> val_acc={val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = clf
                best_params = {
                    "n_estimators": 150,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                    "val_accuracy": round(val_acc, 4),
                }

    best_params["tuning_seconds"] = round(time.perf_counter() - t_start, 2)
    assert best_model is not None
    return best_model, best_params


def _tune_svm(
    train_df: pd.DataFrame,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    subsample_n: int = 22000,
) -> tuple[Pipeline, dict[str, Any]]:
    strat_key = train_df["label"].astype(str) + "|" + train_df["snr"].astype(str)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=subsample_n, random_state=seed)
    sub_idx, _ = next(sss.split(train_df, strat_key))
    sub_df = train_df.iloc[sub_idx]
    x_sub = sub_df[FEATURE_NAMES].to_numpy()
    y_sub = sub_df["label"].to_numpy()

    best_acc = -1.0
    best_model: Pipeline | None = None
    best_params: dict[str, Any] = {}
    t_start = time.perf_counter()

    for c_val in (3.0, 10.0):
        for gamma in ("scale", 0.05):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            C=c_val,
                            kernel="rbf",
                            gamma=gamma,
                            probability=True,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            )
            pipe.fit(x_sub, y_sub)
            val_acc = float(accuracy_score(y_val, pipe.predict(x_val)))
            print(f"  SVM C={c_val}, gamma={gamma} (n={subsample_n}) -> val_acc={val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = pipe
                best_params = {
                    "C": c_val,
                    "gamma": gamma,
                    "train_subsample": subsample_n,
                    "val_accuracy": round(val_acc, 4),
                }

    best_params["tuning_seconds"] = round(time.perf_counter() - t_start, 2)
    assert best_model is not None
    return best_model, best_params


def _inject_128_anomaly(iq: np.ndarray, anomaly_type: str, rng: np.random.Generator) -> np.ndarray:
    x = iq.astype(np.complex64).copy()
    n = len(x)
    sig_std = float(np.sqrt(np.mean(np.abs(x) ** 2))) + 1e-9
    t = np.arange(n, dtype=np.float64)
    if anomaly_type == "cw_spur":
        f_off = float(rng.choice([-0.35, -0.25, 0.25, 0.35]))
        spur = (3.5 * sig_std) * np.exp(1j * 2.0 * np.pi * f_off * t)
        return (x + spur).astype(np.complex64)
    if anomaly_type == "burst":
        start = int(rng.integers(10, n - 26))
        x[start : start + 16] += (6.0 * sig_std) * np.exp(
            1j * rng.uniform(0, 2 * np.pi, size=16)
        ).astype(np.complex64)
        return x
    if anomaly_type == "wideband_jammer":
        noise = (rng.normal(0, 1, size=n) + 1j * rng.normal(0, 1, size=n)) / np.sqrt(2.0)
        return (x + (4.0 * sig_std) * noise).astype(np.complex64)
    raise ValueError(anomaly_type)


def _train_and_eval_iforest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    npz_x: np.ndarray,
    seed: int = 42,
) -> tuple[Pipeline, dict[str, Any], dict[str, Any]]:
    # Train on SNR >= 0 dB in-distribution windows so normal spectral/constellation structure is clean
    norm_train = train_df[train_df["snr"] >= 0]
    x_tr = norm_train[FEATURE_NAMES].to_numpy()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(n_estimators=200, contamination=0.03, random_state=seed, n_jobs=-1)),
        ]
    )
    pipe.fit(x_tr)
    raw_scores = pipe.decision_function(x_tr)
    raw_min = float(np.min(raw_scores))
    raw_max = float(np.max(raw_scores))
    norm_train_scores = np.clip((raw_max - raw_scores) / max(raw_max - raw_min, 1e-9), 0.0, 1.0)
    threshold = round(float(np.quantile(norm_train_scores, 0.97)), 4)

    def _score(feats: np.ndarray) -> np.ndarray:
        raw = pipe.decision_function(feats)
        return np.clip((raw_max - raw) / max(raw_max - raw_min, 1e-9), 0.0, 1.0)

    # Normal test FPR (SNR >= 0 dB)
    norm_test = test_df[test_df["snr"] >= 0]
    norm_test_scores = _score(norm_test[FEATURE_NAMES].to_numpy())
    fpr = round(float(np.mean(norm_test_scores >= threshold)), 4)

    # (a) Held-out-class novelty: hold out AM-SSB and PAM4
    held_out = {"AM-SSB", "PAM4"}
    known_train = norm_train[~norm_train["label"].isin(held_out)]
    nov_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(n_estimators=200, contamination=0.03, random_state=seed, n_jobs=-1)),
        ]
    )
    nov_pipe.fit(known_train[FEATURE_NAMES].to_numpy())
    nov_raw_tr = nov_pipe.decision_function(known_train[FEATURE_NAMES].to_numpy())
    nmin, nmax = float(np.min(nov_raw_tr)), float(np.max(nov_raw_tr))
    nov_thr = float(np.quantile(np.clip((nmax - nov_raw_tr) / max(nmax - nmin, 1e-9), 0.0, 1.0), 0.97))

    known_te = norm_test[~norm_test["label"].isin(held_out)]
    novel_te = norm_test[norm_test["label"].isin(held_out)]
    k_scores = np.clip((nmax - nov_pipe.decision_function(known_te[FEATURE_NAMES].to_numpy())) / max(nmax - nmin, 1e-9), 0.0, 1.0)
    n_scores = np.clip((nmax - nov_pipe.decision_function(novel_te[FEATURE_NAMES].to_numpy())) / max(nmax - nmin, 1e-9), 0.0, 1.0)
    auroc = round(float(roc_auc_score(np.concatenate([np.zeros(len(k_scores)), np.ones(len(n_scores))]), np.concatenate([k_scores, n_scores]))), 4)
    nov_det_rate = round(float(np.mean(n_scores >= nov_thr)), 4)

    # (b) Synthetic anomaly injections onto untouched test windows (SNR >= 0 dB)
    rng = np.random.default_rng(seed + 500)
    sample_rows = norm_test.sample(n=300, random_state=seed)["row_id"].to_numpy()
    det_rates: dict[str, float] = {}
    for atype in ("cw_spur", "burst", "wideband_jammer"):
        feats_inj = np.vstack([extract_features(_inject_128_anomaly(npz_x[rid], atype, rng), fs=1.0) for rid in sample_rows])
        sc = _score(feats_inj)
        det_rates[atype] = round(float(np.mean(sc >= threshold)), 4)

    feat_means = np.mean(x_tr, axis=0).tolist()
    feat_stds = np.where(np.std(x_tr, axis=0) > 1e-9, np.std(x_tr, axis=0), 1.0).tolist()

    meta = {
        "model_name": "anomaly_iforest",
        "dataset": "DeepSig RadioML 2016.10A",
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "train_samples": int(len(norm_train)),
        "contamination": 0.03,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "threshold": threshold,
        "feature_means": feat_means,
        "feature_stds": feat_stds,
    }
    eval_out = {
        "normal_test_count": int(len(norm_test)),
        "false_positive_rate": fpr,
        "held_out_novelty": {
            "held_out_classes": sorted(held_out),
            "known_test_count": int(len(known_te)),
            "novel_test_count": int(len(novel_te)),
            "auroc": auroc,
            "detection_rate_at_threshold": nov_det_rate,
        },
        "injected_anomalies": {
            "note": "Synthetic anomalies injected onto untouched RadioML 2016.10A test windows (SNR >= 0 dB).",
            "samples_per_anomaly_type": 300,
            "detection_rates": det_rates,
        },
        "detection_rates": det_rates,
        "samples_per_anomaly_type": 300,
    }
    return pipe, meta, eval_out


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    classes: list[str] = card["classes"]
    snrs: list[int] = card["snr_levels_db"]

    print(f"Loading cached features from {PARQUET_PATH}...")
    df = pd.read_parquet(PARQUET_PATH)
    npz = np.load(NPZ_PATH, allow_pickle=False)
    npz_x = npz["X"]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    x_train = train_df[FEATURE_NAMES].to_numpy()
    y_train = train_df["label"].to_numpy()
    x_val = val_df[FEATURE_NAMES].to_numpy()
    y_val = val_df["label"].to_numpy()
    x_test = test_df[FEATURE_NAMES].to_numpy()
    y_test = test_df["label"].to_numpy()

    print("Tuning Random Forest (Track A: 11 classes) on validation split...")
    rf_model, rf_params = _tune_rf(x_train, y_train, x_val, y_val, seed=42)
    rf_eval = _eval_classifier(rf_model, x_test, y_test, classes)
    hi_mask = test_df["snr"].to_numpy() >= 10
    rf_eval_high_snr = _eval_classifier(rf_model, x_test[hi_mask], y_test[hi_mask], classes)
    print(f"Track A RF Test Acc (all SNR): {rf_eval['accuracy']:.4f}, SNR>=10: {rf_eval_high_snr['accuracy']:.4f}")

    joblib.dump(rf_model, MODELS_DIR / "random_forest.joblib", compress=3)
    rf_meta = {
        "model_name": "random_forest",
        "dataset": card["name"],
        "dataset_version": card["version"],
        "dataset_sha256": card["archive_sha256"],
        "license": card["license"],
        "window_length": card["window_length"],
        "split_seed": 42,
        "class_order": classes,
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_size": int(len(df)),
        "snr_range_db": [min(snrs), max(snrs)],
        "metrics": rf_eval,
        "high_snr_metrics": rf_eval_high_snr,
        "best_params": rf_params,
    }
    (MODELS_DIR / "random_forest.meta.json").write_text(json.dumps(rf_meta, indent=2), encoding="utf-8")

    print("Tuning SVM (RBF) on validation split...")
    svm_model, svm_params = _tune_svm(train_df, x_val, y_val, seed=42, subsample_n=22000)
    svm_eval = _eval_classifier(svm_model, x_test, y_test, classes)
    print(f"Track A SVM Test Acc: {svm_eval['accuracy']:.4f}")

    joblib.dump(svm_model, MODELS_DIR / "svm.joblib", compress=3)
    svm_meta = {
        "model_name": "svm",
        "dataset": card["name"],
        "dataset_version": card["version"],
        "dataset_sha256": card["archive_sha256"],
        "license": card["license"],
        "window_length": card["window_length"],
        "split_seed": 42,
        "class_order": classes,
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_size": int(len(df)),
        "snr_range_db": [min(snrs), max(snrs)],
        "metrics": svm_eval,
        "best_params": svm_params,
    }
    (MODELS_DIR / "svm.meta.json").write_text(json.dumps(svm_meta, indent=2), encoding="utf-8")

    # Track B: 6 overlapping project classes
    print("Training Track B Random Forest (6 overlapping classes)...")
    tr_b = train_df[train_df["label"].isin(TRACK_B_CLASSES)]
    te_b = test_df[test_df["label"].isin(TRACK_B_CLASSES)]
    rf_b = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf_b.fit(tr_b[FEATURE_NAMES].to_numpy(), tr_b["label"].to_numpy())
    track_b_eval = _eval_classifier(rf_b, te_b[FEATURE_NAMES].to_numpy(), te_b["label"].to_numpy(), TRACK_B_CLASSES)
    print(f"Track B RF Test Acc (6 classes): {track_b_eval['accuracy']:.4f}")

    # Accuracy & Macro-F1 vs SNR (all 20 SNR levels)
    print("Computing Accuracy & Macro-F1 vs SNR...")
    rf_pred_all = rf_model.predict(x_test)
    svm_pred_all = svm_model.predict(x_test)
    snr_vals = test_df["snr"].to_numpy()
    snr_curve: list[dict[str, Any]] = []
    for s in snrs:
        m = snr_vals == s
        snr_curve.append(
            {
                "snr_db": int(s),
                "random_forest": round(float(accuracy_score(y_test[m], rf_pred_all[m])), 4),
                "random_forest_macro_f1": round(float(f1_score(y_test[m], rf_pred_all[m], average="macro", zero_division=0)), 4),
                "svm": round(float(accuracy_score(y_test[m], svm_pred_all[m])), 4),
                "svm_macro_f1": round(float(f1_score(y_test[m], svm_pred_all[m], average="macro", zero_division=0)), 4),
            }
        )

    # Baselines & Ablations
    print("Running baselines & feature ablations...")
    cumulant_cols = {"cumulant_c20_abs", "cumulant_c40_abs", "cumulant_c41_abs", "cumulant_c42_abs"}
    spectral_cols = {
        "spectral_entropy",
        "norm_bw_99",
        "spectral_flatness",
        "spectral_kurtosis",
        "psd_peak_to_median_db",
        "num_psd_peaks_10db",
    }
    amp_phase_cols = {
        "amp_mean",
        "amp_std",
        "amp_skew",
        "amp_kurtosis",
        "amp_std_over_mean",
        "amp_max_over_mean",
        "f_inst_std",
        "f_inst_kurtosis",
        "f_inst_max_abs",
    }
    reduced_cols = FEATURE_NAMES[:13]  # amp + f_inst + cumulants only

    ablations: list[dict[str, Any]] = [
        {
            "condition": "Chance Baseline (1/11)",
            "num_features": 0,
            "test_accuracy": round(1.0 / len(classes), 4),
            "macro_f1": round(1.0 / len(classes), 4),
        },
        {
            "condition": "SVM (RBF, 29 features)",
            "num_features": 29,
            "test_accuracy": svm_eval["accuracy"],
            "macro_f1": svm_eval["macro_f1"],
        },
        {
            "condition": "Proposed RF (29 features)",
            "num_features": 29,
            "test_accuracy": rf_eval["accuracy"],
            "macro_f1": rf_eval["macro_f1"],
        },
    ]
    for name, cols in [
        ("Reduced Baseline (Amp+Freq+Cumulants, 13 feat)", reduced_cols),
        ("Ablation: RF without cumulants", [c for c in FEATURE_NAMES if c not in cumulant_cols]),
        ("Ablation: RF without spectral features", [c for c in FEATURE_NAMES if c not in spectral_cols]),
        ("Ablation: RF without amp/phase stats", [c for c in FEATURE_NAMES if c not in amp_phase_cols]),
    ]:
        clf = RandomForestClassifier(
            n_estimators=rf_params["n_estimators"],
            max_depth=rf_params["max_depth"],
            min_samples_leaf=rf_params["min_samples_leaf"],
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(train_df[cols].to_numpy(), y_train)
        yp = clf.predict(test_df[cols].to_numpy())
        ablations.append(
            {
                "condition": name,
                "num_features": len(cols),
                "test_accuracy": round(float(accuracy_score(y_test, yp)), 4),
                "macro_f1": round(float(f1_score(y_test, yp, average="macro", zero_division=0)), 4),
            }
        )

    # Cross-dataset domain-shift test: RadioML-trained RF -> project synthetic generator (128-sample slices)
    print("Running cross-dataset domain-shift test (RadioML -> project synthetic)...")
    cross_x: list[np.ndarray] = []
    cross_y: list[str] = []
    rng = np.random.default_rng(777)
    for proj_cls, rml_cls in TRACK_B_MAP.items():
        for snr_db in (0.0, 10.0, 18.0):
            for _ in range(100):
                iq_gen, _ = generate(proj_cls, snr_db=snr_db, num_samples=128, sample_rate_hz=1_000_000.0, seed=int(rng.integers(0, 2**31 - 1)), extra="none")
                cross_x.append(extract_features(iq_gen, fs=1.0))
                cross_y.append(rml_cls)
    cross_pred = rf_model.predict(np.vstack(cross_x))
    cross_acc = round(float(accuracy_score(cross_y, cross_pred)), 4)
    cross_f1 = round(float(f1_score(cross_y, cross_pred, average="macro", zero_division=0)), 4)
    print(f"Cross-dataset (RadioML RF -> synthetic 128-sample windows, 6 classes): acc={cross_acc:.4f}, macro_f1={cross_f1:.4f}")

    # Inference latency (single window & batch of 200 windows)
    single_times: list[float] = []
    for i in range(50):
        t0 = time.perf_counter()
        rf_model.predict(x_test[i : i + 1])
        single_times.append((time.perf_counter() - t0) * 1000.0)
    batch_times: list[float] = []
    for i in range(20):
        t0 = time.perf_counter()
        rf_model.predict(x_test[i * 200 : (i + 1) * 200])
        batch_times.append((time.perf_counter() - t0) * 1000.0)
    latency_summary = {
        "single_window_median_ms": round(float(np.median(single_times)), 2),
        "single_window_p95_ms": round(float(np.percentile(single_times, 95)), 2),
        "batch_200_median_ms": round(float(np.median(batch_times)), 2),
        "batch_200_p95_ms": round(float(np.percentile(batch_times, 95)), 2),
    }

    # Isolation Forest anomaly detection
    print("Training & evaluating Isolation Forest on RadioML...")
    anom_pipe, anom_meta, anom_eval = _train_and_eval_iforest(train_df, test_df, npz_x, seed=42)
    joblib.dump(anom_pipe, MODELS_DIR / "anomaly_iforest.joblib", compress=3)
    (MODELS_DIR / "anomaly_iforest.meta.json").write_text(json.dumps(anom_meta, indent=2), encoding="utf-8")

    # Feature importances
    feat_imp = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(FEATURE_NAMES, rf_model.feature_importances_, strict=True)],
        key=lambda d: d["importance"],
        reverse=True,
    )

    eval_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": card["name"],
            "version": card["version"],
            "license": card["license"],
            "archive_sha256": card["archive_sha256"],
            "window_length": card["window_length"],
            "citation": card["citation"],
            "leakage_note": card["leakage_note"],
        },
        "classes": classes,
        "dataset_size": int(len(df)),
        "split_sizes": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "models": {"random_forest": rf_eval, "svm": svm_eval},
        "high_snr_random_forest": rf_eval_high_snr,
        "track_b_subset": {"classes": TRACK_B_CLASSES, "random_forest": track_b_eval},
        "accuracy_vs_snr": snr_curve,
        "ablations": ablations,
        "cross_dataset_test": {
            "description": "RadioML 2016.10A Track A RF evaluated on 1,800 synthetic 128-sample windows (6 matching classes, 0/10/18 dB SNR)",
            "num_windows": len(cross_y),
            "accuracy": cross_acc,
            "macro_f1": cross_f1,
        },
        "latency": latency_summary,
        "feature_importances": feat_imp,
        "anomaly": anom_eval,
    }
    (MODELS_DIR / "evaluation_metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    print(f"Saved all RadioML models and evaluation_metrics.json to {MODELS_DIR}")


if __name__ == "__main__":
    main()
