"""Train PyTorch 1D-CNN (AMC1DCNN) on RadioML 2016.10A and tune Late Fusion with Hybrid HistGB."""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.classifier import FAMILY_MAP  # noqa: E402
from app.ml.cnn1d import AMC1DCNN, iq_windows_to_tensor_array  # noqa: E402

DATA_DIR = ROOT / "backend" / "datasets" / "radioml2016a"
MODELS_DIR = ROOT / "backend" / "trained_models"


def eval_predictions(y_true: np.ndarray, probs: np.ndarray, classes: list[str], snr: np.ndarray, tau: float = 0.60):
    pred_idx = np.argmax(probs, axis=1)
    pred_lbl = np.array([classes[i] for i in pred_idx])
    true_lbl = np.array([classes[i] for i in y_true])
    max_p = np.max(probs, axis=1)

    fam_true = np.array([FAMILY_MAP.get(lbl, lbl) for lbl in true_lbl])
    fam_pred = np.array([FAMILY_MAP.get(lbl, lbl) for lbl in pred_lbl])

    def _subset(mask):
        yt = y_true[mask]
        yp = pred_idx[mask]
        mp = max_p[mask]
        ft = fam_true[mask]
        fp = fam_pred[mask]
        sel = mp >= tau
        return {
            "count": int(np.sum(mask)),
            "class_acc": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro")), 4),
            "family_acc": round(float(np.mean(ft == fp)), 4),
            "selective_acc": round(float(np.mean(yt[sel] == yp[sel])), 4) if np.any(sel) else 0.0,
            "coverage": round(float(np.mean(sel)), 4),
        }

    return {
        "all_snr": _subset(np.ones(len(y_true), dtype=bool)),
        "high_snr_ge10": _subset(snr >= 10),
    }


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    npz = np.load(DATA_DIR / "radioml2016a.npz")
    X_iq = npz["X"]
    y_raw = npz["y"]
    snr = npz["snr"]

    splits = json.loads((DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    val_idx = np.asarray(splits["val_idx"], dtype=np.int64)
    test_idx = np.asarray(splits["test_idx"], dtype=np.int64)

    histgb_meta = json.loads((MODELS_DIR / "hybrid_histgb.meta.json").read_text(encoding="utf-8"))
    classes = list(histgb_meta["class_order"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.asarray([class_to_idx[str(lbl)] for lbl in y_raw], dtype=np.int64)

    print("Preparing normalized (N, 2, 128) tensors...")
    X_tensor = iq_windows_to_tensor_array(X_iq)
    X_tr = torch.from_numpy(X_tensor[train_idx])
    y_tr = torch.from_numpy(y_idx[train_idx])
    X_va = torch.from_numpy(X_tensor[val_idx])
    y_va = torch.from_numpy(y_idx[val_idx])
    X_te = torch.from_numpy(X_tensor[test_idx])

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=512, shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=1024, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = AMC1DCNN(num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for bx, _ in val_loader:
                val_preds.append(torch.argmax(model(bx), dim=1).numpy())
        val_acc = float(accuracy_score(y_idx[val_idx], np.concatenate(val_preds)))
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={total_loss / len(train_idx):.4f} | val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    def predict_probs(t_arr: torch.Tensor) -> np.ndarray:
        loader = DataLoader(TensorDataset(t_arr), batch_size=1024, shuffle=False)
        out = []
        with torch.no_grad():
            for (bx,) in loader:
                out.append(torch.softmax(model(bx), dim=1).numpy())
        return np.vstack(out)

    cnn_val_probs = predict_probs(X_va)
    cnn_test_probs = predict_probs(X_te)

    # Load Hybrid HistGB and compute validation & test probabilities
    df_v2 = pd.read_parquet(DATA_DIR / "features_radioml2016a_v2.parquet")
    fnames_v2 = list(histgb_meta["feature_names"])
    histgb = joblib.load(MODELS_DIR / "hybrid_histgb.joblib")
    histgb_val_probs = histgb.predict_proba(df_v2.iloc[val_idx][fnames_v2].to_numpy(dtype=np.float32))
    histgb_test_probs = histgb.predict_proba(df_v2.iloc[test_idx][fnames_v2].to_numpy(dtype=np.float32))

    # Tune fusion weight w_cnn strictly on Validation set
    best_w = 0.0
    best_fus_val_acc = -1.0
    for w in np.linspace(0.0, 1.0, 21):
        w_f = round(float(w), 2)
        fus_p = w_f * cnn_val_probs + (1.0 - w_f) * histgb_val_probs
        acc = float(accuracy_score(y_idx[val_idx], np.argmax(fus_p, axis=1)))
        if acc > best_fus_val_acc:
            best_fus_val_acc = acc
            best_w = w_f

    fusion_test_probs = best_w * cnn_test_probs + (1.0 - best_w) * histgb_test_probs

    cnn_metrics = eval_predictions(y_idx[test_idx], cnn_test_probs, classes, snr[test_idx])
    histgb_metrics = eval_predictions(y_idx[test_idx], histgb_test_probs, classes, snr[test_idx])
    fusion_metrics = eval_predictions(y_idx[test_idx], fusion_test_probs, classes, snr[test_idx])

    print("\n=== HELD-OUT TEST RESULTS (33,000 windows) ===")
    print(f"Best validation fusion weight w_cnn = {best_w:.2f} (val_acc={best_fus_val_acc:.4f})")
    print("Hybrid HistGB :", histgb_metrics)
    print("1D-CNN        :", cnn_metrics)
    print("Hybrid Fusion :", fusion_metrics)

    # Save 1D-CNN weights and metadata
    torch.save(best_state, MODELS_DIR / "cnn_1d.pt")
    trained_at = datetime.now(UTC).isoformat()
    cnn_meta = {
        "model_name": "cnn_1d",
        "architecture": "AMC1DCNN",
        "dataset": "DeepSig RadioML 2016.10A",
        "window_length": 128,
        "class_order": classes,
        "trained_at": trained_at,
        "torch_version": torch.__version__,
        "val_accuracy": round(best_val_acc, 4),
        "metrics": cnn_metrics,
    }
    (MODELS_DIR / "cnn_1d.meta.json").write_text(json.dumps(cnn_meta, indent=2), encoding="utf-8")

    fusion_meta = {
        "model_name": "hybrid_fusion",
        "components": ["hybrid_histgb", "cnn_1d"],
        "w_cnn": best_w,
        "w_histgb": round(1.0 - best_w, 2),
        "window_length": 128,
        "class_order": classes,
        "trained_at": trained_at,
        "val_accuracy": round(best_fus_val_acc, 4),
        "metrics": fusion_metrics,
    }
    (MODELS_DIR / "hybrid_fusion.meta.json").write_text(json.dumps(fusion_meta, indent=2), encoding="utf-8")
    (MODELS_DIR / "cnn_fusion_metrics.json").write_text(
        json.dumps(
            {
                "best_w_cnn": best_w,
                "val_fusion_acc": round(best_fus_val_acc, 4),
                "hybrid_histgb_test": histgb_metrics,
                "cnn_1d_test": cnn_metrics,
                "hybrid_fusion_test": fusion_metrics,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
