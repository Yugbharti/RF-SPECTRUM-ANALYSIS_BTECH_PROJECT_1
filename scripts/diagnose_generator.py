"""Step 1: Diagnose feature-distribution mismatch between RadioML 2016.10A TRAIN split and textbook generator."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.dsp.generators import generate  # noqa: E402
from app.ml.features import FEATURE_NAMES, extract_features  # noqa: E402

PARQUET_PATH = BACKEND_DIR / "datasets" / "radioml2016a" / "features_radioml2016a.parquet"
DIAG_DIR = ROOT / "report" / "figures" / "diagnostics"
TABLES_DIR = ROOT / "report" / "tables"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {
    "AM": "AM-DSB",
    "FM": "WBFM",
    "BPSK": "BPSK",
    "QPSK": "QPSK",
    "8PSK": "8PSK",
    "16QAM": "QAM16",
}


def diagnose(
    gen_fn=None,
    profile_name: str = "textbook",
    snrs: tuple[int, ...] = (0, 10, 18),
    n_per_cell: int = 200,
    seed: int = 123,
) -> dict[str, object]:
    """Compare RadioML TRAIN windows against generated windows (NO test split used)."""
    df_all = pd.read_parquet(PARQUET_PATH)
    train_df = df_all[(df_all["split"] == "train") & (df_all["snr"].isin(snrs))].copy()

    rng = np.random.default_rng(seed)
    gen_rows: list[dict[str, object]] = []
    for proj_cls, rml_cls in CLASS_MAP.items():
        target_cls = rml_cls if gen_fn is not None else proj_cls
        for s in snrs:
            for _ in range(n_per_cell):
                rseed = int(rng.integers(0, 2**31 - 1))
                if gen_fn is None:
                    iq, _ = generate(target_cls, snr_db=float(s), num_samples=128, sample_rate_hz=1_000_000.0, seed=rseed)
                else:
                    iq, _ = gen_fn(rml_cls, snr_db=float(s), seed=rseed, num_samples=128)
                feats = extract_features(iq, fs=1.0)
                row: dict[str, object] = {"label": rml_cls, "snr": s}
                for fn, fv in zip(FEATURE_NAMES, feats, strict=True):
                    row[fn] = float(fv)
                gen_rows.append(row)
    gen_df = pd.DataFrame(gen_rows)

    # Per-class domain classifier AUC and KS/Wasserstein distances
    class_summary: list[dict[str, object]] = []
    feature_gaps: dict[str, list[float]] = {f: [] for f in FEATURE_NAMES}

    for rml_cls in sorted(CLASS_MAP.values()):
        real_c = train_df[train_df["label"] == rml_cls].sample(
            n=min(len(gen_df[gen_df["label"] == rml_cls]), len(train_df[train_df["label"] == rml_cls])),
            random_state=seed,
        )
        gen_c = gen_df[gen_df["label"] == rml_cls]

        x_dom = np.vstack([real_c[FEATURE_NAMES].to_numpy(), gen_c[FEATURE_NAMES].to_numpy()])
        y_dom = np.concatenate([np.ones(len(real_c)), np.zeros(len(gen_c))])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        clf = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=seed, n_jobs=-1)
        probs = cross_val_predict(clf, x_dom, y_dom, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y_dom, probs))

        ks_vals = []
        w_vals = []
        for fn in FEATURE_NAMES:
            r_vals = real_c[fn].to_numpy()
            g_vals = gen_c[fn].to_numpy()
            ks = float(ks_2samp(r_vals, g_vals).statistic)
            std_r = float(np.std(r_vals)) + 1e-9
            w = float(wasserstein_distance(r_vals / std_r, g_vals / std_r))
            ks_vals.append(ks)
            w_vals.append(w)
            feature_gaps[fn].append(ks)

        class_summary.append(
            {
                "class": rml_cls,
                "domain_auc": round(auc, 4),
                "mean_ks": round(float(np.mean(ks_vals)), 4),
                "mean_norm_wasserstein": round(float(np.mean(w_vals)), 4),
            }
        )

    mean_ks_by_feat = sorted(
        [(fn, round(float(np.mean(vals)), 4)) for fn, vals in feature_gaps.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    # Check FM vs GFSK / CPFSK / WBFM f_inst_std specifically
    fm_gen_finst = float(gen_df[gen_df["label"] == "WBFM"]["f_inst_std"].mean())
    rml_wbfm_finst = float(train_df[train_df["label"] == "WBFM"]["f_inst_std"].mean())
    rml_gfsk_finst = float(train_df[train_df["label"] == "GFSK"]["f_inst_std"].mean())
    rml_cpfsk_finst = float(train_df[train_df["label"] == "CPFSK"]["f_inst_std"].mean())

    # Save CSV
    csv_path = TABLES_DIR / f"generator_gap_{profile_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_summary[0].keys()))
        writer.writeheader()
        writer.writerows(class_summary)

    # Plot top 8 gap features
    top8 = [fn for fn, _ in mean_ks_by_feat[:8]]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, fn in zip(axes.flat, top8, strict=True):
        r_all = train_df[train_df["label"].isin(CLASS_MAP.values())][fn].to_numpy()
        g_all = gen_df[fn].to_numpy()
        lo, hi = np.percentile(np.concatenate([r_all, g_all]), [1, 99])
        bins = np.linspace(lo, hi, 30) if hi > lo else 10
        ax.hist(r_all, bins=bins, density=True, alpha=0.55, label="RadioML Train", color="#0284c7")
        ax.hist(g_all, bins=bins, density=True, alpha=0.55, label=profile_name, color="#f97316")
        ax.set_title(fn, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7.5)
    axes.flat[0].legend(fontsize=7.5)
    fig.suptitle(f"Top 8 Feature-Distribution Gaps: RadioML 2016.10A Train vs. {profile_name}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(DIAG_DIR / f"{profile_name}_top8_gaps.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "profile": profile_name,
        "class_summary": class_summary,
        "mean_domain_auc": round(float(np.mean([c["domain_auc"] for c in class_summary])), 4),
        "mean_ks": round(float(np.mean([c["mean_ks"] for c in class_summary])), 4),
        "top8_features": mean_ks_by_feat[:8],
        "f_inst_std_check": {
            "generated_fm_wbfm": round(fm_gen_finst, 4),
            "radioml_train_wbfm": round(rml_wbfm_finst, 4),
            "radioml_train_gfsk": round(rml_gfsk_finst, 4),
            "radioml_train_cpfsk": round(rml_cpfsk_finst, 4),
        },
    }


if __name__ == "__main__":
    res = diagnose(gen_fn=None, profile_name="textbook")
    print("Baseline textbook diagnosis:", res)
    lines = [
        "# Generator Mismatch Diagnosis (`textbook` vs. RadioML 2016.10A Train Split)",
        "",
        "Evaluated strictly on RadioML `TRAIN` split (`{0, 10, 18}` dB SNR) vs. `3,600` textbook-generator `128`-sample windows.",
        "",
        f"- **Mean Domain-Classifier ROC-AUC (Real vs. Generated):** `{res['mean_domain_auc']}` (1.0 = completely distinguishable; 0.5 = indistinguishable)",
        f"- **Mean KS Statistic across 29 features:** `{res['mean_ks']}`",
        "",
        "## Per-Class Realism & Gap Summary",
        "",
        "| Class | Domain-Classifier AUC | Mean KS | Mean Norm. Wasserstein |",
        "|---|---:|---:|---:|",
    ]
    for row in res["class_summary"]:
        lines.append(
            f"| {row['class']} | {row['domain_auc']:.4f} | {row['mean_ks']:.4f} | {row['mean_norm_wasserstein']:.4f} |"
        )
    chk = res["f_inst_std_check"]
    lines.extend(
        [
            "",
            "## `f_inst_std` Verification (`FM` -> `GFSK`/`CPFSK` Symptom)",
            "",
            f"- Textbook `FM` mean `f_inst_std`: `{chk['generated_fm_wbfm']}`",
            f"- RadioML Train `WBFM` mean `f_inst_std`: `{chk['radioml_train_wbfm']}`",
            f"- RadioML Train `GFSK` mean `f_inst_std`: `{chk['radioml_train_gfsk']}`",
            f"- RadioML Train `CPFSK` mean `f_inst_std`: `{chk['radioml_train_cpfsk']}`",
            "",
            "## Top 8 Largest-Gap Features (Mean KS)",
            "",
        ]
    )
    for fn, ks in res["top8_features"]:
        lines.append(f"- `{fn}`: `{ks:.4f}`")
    (ROOT / "docs" / "generator-gap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote docs/generator-gap.md and report/figures/diagnostics/textbook_top8_gaps.png")
