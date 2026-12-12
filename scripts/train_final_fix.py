"""P2 + P3 + P5 + P7: 51-feature HistGradientBoosting, Hybrid training, Family-level, and Abstain evaluation."""

from __future__ import annotations

import csv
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
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.dsp.generators_radioml import generate_radioml_like, get_radioml_classes  # noqa: E402
from app.ml.features import FEATURE_NAMES, FEATURE_NAMES_V2, extract_features_v2  # noqa: E402

DATA_DIR = BACKEND_DIR / "datasets" / "radioml2016a"
NPZ_PATH = DATA_DIR / "radioml2016a.npz"
SPLITS_PATH = DATA_DIR / "splits.json"
CARD_PATH = DATA_DIR / "DATASET_CARD.json"
V2_PARQUET = DATA_DIR / "features_radioml2016a_v2.parquet"
MODELS_DIR = BACKEND_DIR / "trained_models"
TABLES_DIR = ROOT / "report" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

FAMILY_MAP: dict[str, str] = {
    "BPSK": "PSK",
    "QPSK": "PSK",
    "8PSK": "PSK",
    "QAM16": "QAM",
    "QAM64": "QAM",
    "PAM4": "PAM",
    "GFSK": "FSK",
    "CPFSK": "FSK",
    "AM-DSB": "AM",
    "AM-SSB": "AM",
    "WBFM": "FM",
}


def _extract_v2_batch(batch: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features_v2(w, fs=1.0) for w in batch])


def build_or_load_v2_features() -> pd.DataFrame:
    if V2_PARQUET.exists():
        print(f"Loading cached v2 features from {V2_PARQUET}...")
        return pd.read_parquet(V2_PARQUET)

    npz = np.load(NPZ_PATH, allow_pickle=False)
    x_iq = npz["X"]
    y = npz["y"]
    snr = npz["snr"]
    row_id = npz["row_id"]
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    split_col = np.empty(len(x_iq), dtype=object)
    split_col[splits["train_idx"]] = "train"
    split_col[splits["val_idx"]] = "val"
    split_col[splits["test_idx"]] = "test"

    print(f"Extracting {len(FEATURE_NAMES_V2)} v2 features for {len(x_iq)} windows...")
    t0 = time.perf_counter()
    batches = [x_iq[i : i + 2000] for i in range(0, len(x_iq), 2000)]
    feat_batches = Parallel(n_jobs=-1, backend="loky")(delayed(_extract_v2_batch)(b) for b in batches)
    mat = np.vstack(feat_batches)
    print(f"v2 extraction finished in {time.perf_counter() - t0:.2f} s")

    df = pd.DataFrame(mat, columns=FEATURE_NAMES_V2)
    df["label"] = y
    df["snr"] = snr.astype(np.int32)
    df["split"] = split_col
    df["row_id"] = row_id.astype(np.int32)
    df.to_parquet(V2_PARQUET, index=False)
    return df


def _to_family_probs(probs: np.ndarray, classes: list[str]) -> tuple[np.ndarray, list[str]]:
    families = sorted(set(FAMILY_MAP.values()))
    fam_idx = {f: i for i, f in enumerate(families)}
    out = np.zeros((len(probs), len(families)), dtype=np.float64)
    for j, cls in enumerate(classes):
        out[:, fam_idx[FAMILY_MAP[cls]]] += probs[:, j]
    return out, families


def _eval_preds(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    tau: float | None = None,
) -> dict[str, Any]:
    pred_idx = np.argmax(probs, axis=1)
    y_pred = np.array([classes[i] for i in pred_idx])
    max_p = np.max(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    y_true_fam = np.array([FAMILY_MAP[c] for c in y_true])
    fam_probs, families = _to_family_probs(probs, classes)
    y_pred_fam = np.array([families[i] for i in np.argmax(fam_probs, axis=1)])
    fam_acc = float(accuracy_score(y_true_fam, y_pred_fam))
    fam_f1 = float(f1_score(y_true_fam, y_pred_fam, average="macro", zero_division=0))

    out: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "family_accuracy": round(fam_acc, 4),
        "family_macro_f1": round(fam_f1, 4),
    }
    if tau is not None:
        keep = max_p >= tau
        cov = float(np.mean(keep))
        sel_acc = float(accuracy_score(y_true[keep], y_pred[keep])) if np.any(keep) else 0.0
        out["abstain_tau"] = tau
        out["selective_accuracy"] = round(sel_acc, 4)
        out["coverage"] = round(cov, 4)
    return out


def _generate_matched_set(
    classes: list[str],
    snrs: tuple[int, ...],
    n_per_cell: int,
    seed: int,
    stress: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    override = {"cfo_max_hz": 750.0, "rician_k": 2.0} if stress else None

    def _gen_cell(cls: str, s: int, seeds: list[int]) -> tuple[np.ndarray, list[str], list[int]]:
        xs = []
        for sd in seeds:
            iq, _ = generate_radioml_like(cls, snr_db=float(s), seed=sd, num_samples=128, profile_override=override)
            xs.append(extract_features_v2(iq, fs=1.0))
        return np.vstack(xs), [cls] * len(seeds), [s] * len(seeds)

    tasks = []
    for cls in classes:
        for s in snrs:
            seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(n_per_cell)]
            tasks.append((cls, s, seeds))
    res = Parallel(n_jobs=-1, backend="loky")(delayed(_gen_cell)(c, s, sd) for c, s, sd in tasks)
    x_all = np.vstack([r[0] for r in res])
    y_all = np.concatenate([np.array(r[1]) for r in res])
    s_all = np.concatenate([np.array(r[2]) for r in res])
    return x_all, y_all, s_all


def main() -> None:
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    classes = get_radioml_classes()
    df = build_or_load_v2_features()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    x_tr = train_df[FEATURE_NAMES_V2].to_numpy()
    y_tr = train_df["label"].to_numpy()
    x_va = val_df[FEATURE_NAMES_V2].to_numpy()
    y_va = val_df["label"].to_numpy()
    x_te = test_df[FEATURE_NAMES_V2].to_numpy()
    y_te = test_df["label"].to_numpy()

    # P2 ablation: 29 vs 51 features with HistGradientBoosting
    print("P2: Ablation 29 vs 51 features on VALIDATION...")
    hgb_29 = HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.08, random_state=42)
    hgb_29.fit(train_df[FEATURE_NAMES].to_numpy(), y_tr)
    val_acc_29 = float(accuracy_score(y_va, hgb_29.predict(val_df[FEATURE_NAMES].to_numpy())))

    # Tune HistGradientBoosting (51 features) on VALIDATION
    best_val = -1.0
    best_hgb = None
    best_cfg: dict[str, Any] = {}
    t0 = time.perf_counter()
    for max_iter, lr, md in [(250, 0.08, 8), (350, 0.06, 10)]:
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=lr,
            max_depth=md,
            l2_regularization=1.0,
            random_state=42,
        )
        clf.fit(x_tr, y_tr)
        va = float(accuracy_score(y_va, clf.predict(x_va)))
        print(f"  HistGB iter={max_iter}, lr={lr}, depth={md} -> val_acc={va:.4f}")
        if va > best_val:
            best_val = va
            best_hgb = clf
            best_cfg = {"max_iter": max_iter, "learning_rate": lr, "max_depth": md, "val_accuracy": round(va, 4)}
    hgb_train_s = round(time.perf_counter() - t0, 2)
    assert best_hgb is not None

    # ExtraTrees comparison (P2)
    et = ExtraTreesClassifier(n_estimators=150, max_depth=22, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42)
    et.fit(x_tr, y_tr)
    et_val = round(float(accuracy_score(y_va, et.predict(x_va))), 4)
    print(f"  ExtraTrees (51 feat) -> val_acc={et_val:.4f} | 29-feat HistGB val_acc={val_acc_29:.4f}")

    # P3: Hybrid training (RadioML TRAIN + ~22% matched radioml_like windows from training seeds)
    print("P3: Generating 44,000 matched training windows (seeds 10000+)...")
    x_sim_tr, y_sim_tr, _ = _generate_matched_set(classes, snrs=(-10, -4, 0, 6, 10, 14, 18), n_per_cell=570, seed=10001)
    x_hyb = np.vstack([x_tr, x_sim_tr])
    y_hyb = np.concatenate([y_tr, y_sim_tr])
    hyb_hgb = HistGradientBoostingClassifier(
        max_iter=best_cfg["max_iter"],
        learning_rate=best_cfg["learning_rate"],
        max_depth=best_cfg["max_depth"],
        l2_regularization=1.0,
        random_state=42,
    )
    hyb_hgb.fit(x_hyb, y_hyb)
    hyb_val_acc = round(float(accuracy_score(y_va, hyb_hgb.predict(x_va))), 4)
    print(f"  Hybrid HistGB real val_acc={hyb_val_acc:.4f} vs Pure HistGB val_acc={best_val:.4f}")

    # P5: Choose abstain threshold tau on VALIDATION (SNR >= 10 dB)
    val_hi = val_df["snr"].to_numpy() >= 10
    probs_va_hi = best_hgb.predict_proba(x_va[val_hi])
    hgb_classes = list(best_hgb.classes_)
    tau_sweep = []
    chosen_tau = 0.65
    for tau in (0.40, 0.50, 0.60, 0.65, 0.70, 0.80):
        st = _eval_preds(probs_va_hi, y_va[val_hi], hgb_classes, tau=tau)
        tau_sweep.append(st)
        if st["selective_accuracy"] >= 0.90 and chosen_tau == 0.65:
            chosen_tau = tau

    # Save models
    joblib.dump(best_hgb, MODELS_DIR / "histgb.joblib", compress=3)
    joblib.dump(hyb_hgb, MODELS_DIR / "hybrid_histgb.joblib", compress=3)
    for name, mdl, meta_extra in [
        ("histgb", best_hgb, {"training_rows": len(x_tr), "best_params": best_cfg, "train_seconds": hgb_train_s}),
        ("hybrid_histgb", hyb_hgb, {"training_rows": len(x_hyb), "synthetic_ratio": round(len(x_sim_tr) / len(x_hyb), 4), "best_params": best_cfg}),
    ]:
        meta = {
            "model_name": name,
            "dataset": card["name"],
            "dataset_version": card["version"],
            "dataset_sha256": card["archive_sha256"],
            "license": card["license"],
            "window_length": card["window_length"],
            "split_seed": 42,
            "class_order": list(mdl.classes_),
            "feature_names": FEATURE_NAMES_V2,
            "family_map": FAMILY_MAP,
            "abstain_tau": chosen_tau,
            "trained_at": datetime.now(UTC).isoformat(),
            "sklearn_version": sklearn.__version__,
            "snr_range_db": [-20, 18],
            **meta_extra,
        }
        (MODELS_DIR / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # P7: Final ONE-TIME evaluation on Real RadioML TEST, Fresh Simulator (seed=88888), and STRESS Simulator (seed=77777)
    print("P7: Running final evaluation on Real TEST, Fresh Simulator, and STRESS Simulator...")
    te_hi = test_df["snr"].to_numpy() >= 10
    x_fresh, y_fresh, s_fresh = _generate_matched_set(classes, snrs=(-10, 0, 10, 18), n_per_cell=300, seed=88888, stress=False)
    x_stress, y_stress, s_stress = _generate_matched_set(classes, snrs=(10, 18), n_per_cell=300, seed=77777, stress=True)
    fresh_hi = s_fresh >= 10

    master_rows: list[dict[str, Any]] = []
    for mdl_name, mdl in [("HistGB (51 feat)", best_hgb), ("Hybrid HistGB (51 feat)", hyb_hgb)]:
        m_classes = list(mdl.classes_)
        for eval_name, x_ev, y_ev, snr_lbl in [
            ("Real RadioML TEST", x_te, y_te, "All (-20..18 dB)"),
            ("Real RadioML TEST", x_te[te_hi], y_te[te_hi], ">= 10 dB"),
            ("Fresh radioml_like Simulator", x_fresh, y_fresh, "{-10, 0, 10, 18} dB"),
            ("Fresh radioml_like Simulator", x_fresh[fresh_hi], y_fresh[fresh_hi], ">= 10 dB"),
            ("STRESS radioml_like Simulator", x_stress, y_stress, ">= 10 dB"),
        ]:
            probs = mdl.predict_proba(x_ev)
            res = _eval_preds(probs, y_ev, m_classes, tau=chosen_tau)
            master_rows.append(
                {
                    "model": mdl_name,
                    "evaluation_set": eval_name,
                    "snr_range": snr_lbl,
                    "class_acc": res["accuracy"],
                    "class_macro_f1": res["macro_f1"],
                    "family_acc": res["family_accuracy"],
                    "family_macro_f1": res["family_macro_f1"],
                    "abstain_tau": chosen_tau,
                    "selective_acc": res["selective_accuracy"],
                    "coverage": res["coverage"],
                }
            )

    with (TABLES_DIR / "master_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        writer.writeheader()
        writer.writerows(master_rows)

    # Latency per window (median/p95)
    lat_ms = []
    for i in range(50):
        t1 = time.perf_counter()
        best_hgb.predict_proba(x_te[i : i + 1])
        lat_ms.append((time.perf_counter() - t1) * 1000.0)

    out_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "ablation_29_vs_51_val": {"histgb_29_val_acc": round(val_acc_29, 4), "histgb_51_val_acc": round(best_val, 4), "extratrees_51_val_acc": et_val},
        "hybrid_vs_pure_val": {"pure_histgb_val_acc": round(best_val, 4), "hybrid_histgb_val_acc": hyb_val_acc},
        "abstain_tau_sweep_val_hi_snr": tau_sweep,
        "chosen_tau": chosen_tau,
        "master_results": master_rows,
        "latency_single_window_ms": {"median": round(float(np.median(lat_ms)), 2), "p95": round(float(np.percentile(lat_ms, 95)), 2)},
    }
    (MODELS_DIR / "final_fix_metrics.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print("Master Results:")
    for r in master_rows:
        print(" ", r)


if __name__ == "__main__":
    main()
