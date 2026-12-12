import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.core.config import settings
from app.core.constants import MODULATION_CLASSES
from app.core.errors import ModelNotReadyError
from app.dsp.metrics import compute_signal_metrics
from app.ml.features import FEATURE_NAMES, FEATURE_NAMES_V2, extract_features, extract_features_v2
from app.models.schemas import ClassificationResult, ClassProbability


def _model_paths(model_name: str, models_dir: Path | None = None) -> tuple[Path, Path]:
    base = models_dir or settings.trained_models_dir
    return base / f"{model_name}.joblib", base / f"{model_name}.meta.json"


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Train Random Forest and tune max_depth / min_samples_leaf on validation set only."""
    best_acc = -1.0
    best_model: RandomForestClassifier | None = None
    best_params: dict[str, Any] = {}

    for max_depth in (None, 24, 16):
        for min_leaf in (1, 2, 4):
            clf = RandomForestClassifier(
                n_estimators=300,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            )
            clf.fit(x_train, y_train)
            val_acc = float(accuracy_score(y_val, clf.predict(x_val)))
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = clf
                best_params = {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                    "val_accuracy": round(val_acc, 4),
                }

    assert best_model is not None
    return best_model, best_params


def train_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train RBF SVM pipeline (StandardScaler + SVC) tuned on validation set."""
    best_acc = -1.0
    best_model: Pipeline | None = None
    best_params: dict[str, Any] = {}

    for c_val in (3.0, 10.0):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=c_val,
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        val_acc = float(accuracy_score(y_val, pipe.predict(x_val)))
        if val_acc > best_acc:
            best_acc = val_acc
            best_model = pipe
            best_params = {"C": c_val, "val_accuracy": round(val_acc, 4)}

    assert best_model is not None
    return best_model, best_params


def save_model_with_metadata(
    model: Any,
    model_name: str,
    dataset_size: int,
    metrics: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> None:
    model_path, meta_path = _model_paths(model_name, models_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)

    meta = {
        "model_name": model_name,
        "class_order": MODULATION_CLASSES,
        "feature_names": FEATURE_NAMES,
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_size": dataset_size,
        "snr_range_db": [-10, 20],
        "metrics": metrics,
        **(extra_meta or {}),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


@lru_cache(maxsize=8)
def load_model_and_meta(
    model_name: str,
    models_dir_str: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    models_dir = Path(models_dir_str) if models_dir_str else settings.trained_models_dir
    model_path, meta_path = _model_paths(model_name, models_dir)
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotReadyError()

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_names") not in (FEATURE_NAMES, FEATURE_NAMES_V2):
        raise RuntimeError(f"Feature list mismatch for '{model_name}'. Retrain with `make train`.")
    saved_major = str(meta.get("sklearn_version", "")).split(".")[0]
    current_major = sklearn.__version__.split(".")[0]
    if saved_major != current_major:
        raise RuntimeError(
            f"scikit-learn major version mismatch ({saved_major} vs {current_major}). "
            "Retrain with `make train`."
        )

    model = joblib.load(model_path)
    return model, meta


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
    "AM": "AM",
    "FM": "FM",
    "16QAM": "QAM",
    "Noise": "Noise",
}


@lru_cache(maxsize=2)
def _load_cnn1d_and_meta(models_dir_str: str | None = None) -> tuple[Any, dict[str, Any]]:
    import torch

    from app.ml.cnn1d import AMC1DCNN

    models_dir = Path(models_dir_str) if models_dir_str else settings.trained_models_dir
    pt_path = models_dir / "cnn_1d.pt"
    meta_path = models_dir / "cnn_1d.meta.json"
    if not pt_path.exists() or not meta_path.exists():
        raise ModelNotReadyError()
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = list(meta["class_order"])
    net = AMC1DCNN(num_classes=len(classes))
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net, meta


def _predict_cnn1d_probs(
    windows: list[np.ndarray],
    models_dir_str: str | None = None,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    import torch

    from app.ml.cnn1d import iq_windows_to_tensor_array

    net, meta = _load_cnn1d_and_meta(models_dir_str)
    win_len = int(meta.get("window_length", 128))
    padded = []
    for w in windows:
        if len(w) >= win_len:
            padded.append(w[:win_len])
        else:
            buf = np.zeros(win_len, dtype=np.complex64)
            buf[: len(w)] = w
            padded.append(buf)
    x_arr = iq_windows_to_tensor_array(np.asarray(padded, dtype=np.complex64))
    with torch.no_grad():
        logits = net(torch.from_numpy(x_arr))
        probs = torch.softmax(logits, dim=1).numpy()
    return probs, list(meta["class_order"]), meta


def predict_modulation(
    iq: np.ndarray,
    fs: float,
    model_name: Literal[
        "random_forest", "svm", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"
    ] = "random_forest",
    models_dir: Path | None = None,
    max_windows: int = 200,
    profile: Literal[
        "radioml", "hybrid_histgb", "histgb", "cnn_1d", "hybrid_fusion", "legacy_synthetic"
    ] = "radioml",
) -> ClassificationResult:
    dir_str = str(models_dir) if models_dir else None
    if profile == "legacy_synthetic":
        artifact_name = f"legacy_synthetic_{model_name}"
    elif profile in ("histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"):
        artifact_name = profile
    else:
        artifact_name = model_name

    if artifact_name in ("cnn_1d", "hybrid_fusion"):
        models_base = Path(dir_str) if dir_str else settings.trained_models_dir
        meta_file = models_base / f"{artifact_name}.meta.json"
        if not meta_file.exists():
            raise ModelNotReadyError()
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        win_len = int(meta.get("window_length", 128))
        dataset_name = meta.get("dataset", "DeepSig RadioML 2016.10A")
        total_possible = max(1, len(iq) // win_len)
        n_win = min(total_possible, max_windows)
        if len(iq) >= win_len:
            indices = (
                np.linspace(0, total_possible - 1, num=max_windows, dtype=int)
                if total_possible > max_windows
                else np.arange(total_possible, dtype=int)
            )
            windows = [iq[idx * win_len : (idx + 1) * win_len] for idx in indices]
        else:
            windows = [iq]
        cnn_probs_mat, classes, _ = _predict_cnn1d_probs(windows, dir_str)
        if artifact_name == "hybrid_fusion":
            histgb_model, histgb_meta = load_model_and_meta("hybrid_histgb", dir_str)
            feat_fn = (
                extract_features_v2
                if histgb_meta.get("feature_names") == FEATURE_NAMES_V2
                else extract_features
            )
            feats_mat = np.vstack([feat_fn(w, fs=1.0) for w in windows])
            histgb_probs_mat = histgb_model.predict_proba(feats_mat)
            w_cnn = float(meta.get("w_cnn", 0.5))
            w_histgb = float(meta.get("w_histgb", 1.0 - w_cnn))
            probs_mat = w_cnn * cnn_probs_mat + w_histgb * histgb_probs_mat
        else:
            probs_mat = cnn_probs_mat

        probs_arr = np.mean(probs_mat, axis=0)
        window_count = n_win
        votes: dict[str, int] = {}
        for row_p in probs_mat:
            lbl = str(classes[int(np.argmax(row_p))])
            votes[lbl] = votes.get(lbl, 0) + 1
        window_votes = dict(sorted(votes.items(), key=lambda kv: kv[1], reverse=True))
        model = None
    else:
        model, meta = load_model_and_meta(artifact_name, dir_str)
        classes = list(model.classes_)
        win_len = meta.get("window_length")
        dataset_name = meta.get("dataset")
        feat_fn = (
            extract_features_v2
            if meta.get("feature_names") == FEATURE_NAMES_V2
            else extract_features
        )

        window_count = 1
        window_votes: dict[str, int] | None = None
        if isinstance(win_len, int) and win_len > 0 and len(iq) >= win_len:
            total_possible = len(iq) // win_len
            n_win = min(total_possible, max_windows)
            if total_possible > max_windows:
                indices = np.linspace(0, total_possible - 1, num=max_windows, dtype=int)
            else:
                indices = np.arange(total_possible, dtype=int)
            windows = [iq[idx * win_len : (idx + 1) * win_len] for idx in indices]
            win_fs = 1.0 if dataset_name else fs
            feats_mat = np.vstack([feat_fn(w, fs=win_fs) for w in windows])
            probs_mat = model.predict_proba(feats_mat)
            probs_arr = np.mean(probs_mat, axis=0)
            window_count = n_win
            votes = {}
            for row_p in probs_mat:
                lbl = str(classes[int(np.argmax(row_p))])
                votes[lbl] = votes.get(lbl, 0) + 1
            window_votes = dict(sorted(votes.items(), key=lambda kv: kv[1], reverse=True))
        else:
            feats = feat_fn(iq, fs=fs).reshape(1, -1)
            probs_arr = model.predict_proba(feats)[0]

    paired = sorted(
        zip(classes, probs_arr, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    probabilities = [
        ClassProbability(label=str(lbl), probability=round(float(prob), 4)) for lbl, prob in paired
    ]
    predicted = probabilities[0].label
    confidence = probabilities[0].probability

    top_features: list[tuple[str, float]] = []
    if model is not None and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        fnames = meta.get("feature_names", FEATURE_NAMES)
        ranked = sorted(
            zip(fnames, importances, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:6]
        top_features = [(name, round(float(imp), 4)) for name, imp in ranked]

    warnings: list[str] = []
    sig_metrics = compute_signal_metrics(iq, fs=fs)
    noise_check = compute_signal_metrics(iq, fs=fs, nperseg=min(256, max(16, len(iq) // 4)))
    if "Noise" not in classes and (
        noise_check.snr_db is None
        or (noise_check.snr_db < -18.0 and noise_check.spectral_entropy > 0.96)
    ):
        predicted = "No signal detected"
        warnings.append("No coherent signal detected above noise floor (DSP threshold).")

    snr_bounds = meta.get("snr_range_db", [-10, 20])
    if sig_metrics.snr_db is not None and sig_metrics.snr_db < float(snr_bounds[0]):
        warnings.append(
            f"Estimated SNR is below the training range ({snr_bounds[0]} to {snr_bounds[1]} dB)."
        )
    if not dataset_name and (fs < 500_000.0 or fs > 2_000_000.0):
        warnings.append("Sample rate is outside the primary training range (0.5-2.0 MHz).")
    if not win_len and len(iq) < 2048:
        warnings.append("Short capture (< 2048 samples) may reduce classification stability.")
    if confidence < 0.50:
        warnings.append("Low classification confidence (< 50%).")

    fam_totals: dict[str, float] = {}
    for p in probabilities:
        fam = FAMILY_MAP.get(p.label, p.label)
        fam_totals[fam] = fam_totals.get(fam, 0.0) + p.probability
    fam_probs = [
        ClassProbability(label=k, probability=round(v, 4))
        for k, v in sorted(fam_totals.items(), key=lambda kv: kv[1], reverse=True)
    ]
    fam_pred = "No signal detected" if predicted == "No signal detected" else fam_probs[0].label

    abstain_tau = meta.get("abstain_tau")
    is_uncertain = bool(
        predicted != "No signal detected"
        and isinstance(abstain_tau, (int, float))
        and confidence < float(abstain_tau)
    )
    top_two = probabilities[:2] if is_uncertain else None

    return ClassificationResult(
        model=artifact_name,
        predicted=predicted,
        confidence=confidence,
        probabilities=probabilities,
        top_features=top_features,
        warnings=warnings,
        window_count=window_count,
        window_votes=window_votes,
        dataset_provenance=(
            f"{dataset_name} ({meta.get('license', 'CC BY-NC-SA 4.0')})" if dataset_name else None
        ),
        family_predicted=fam_pred,
        family_probabilities=fam_probs,
        is_uncertain=is_uncertain,
        abstain_threshold=float(abstain_tau) if isinstance(abstain_tau, (int, float)) else None,
        top_two=top_two,
    )
