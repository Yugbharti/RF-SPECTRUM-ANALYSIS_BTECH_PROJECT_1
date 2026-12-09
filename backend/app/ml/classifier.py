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
from app.ml.features import FEATURE_NAMES, extract_features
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


@lru_cache(maxsize=4)
def load_model_and_meta(
    model_name: Literal["random_forest", "svm"],
    models_dir_str: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    models_dir = Path(models_dir_str) if models_dir_str else settings.trained_models_dir
    model_path, meta_path = _model_paths(model_name, models_dir)
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotReadyError()

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_names") != FEATURE_NAMES:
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


def predict_modulation(
    iq: np.ndarray,
    fs: float,
    model_name: Literal["random_forest", "svm"] = "random_forest",
    models_dir: Path | None = None,
) -> ClassificationResult:
    dir_str = str(models_dir) if models_dir else None
    model, _meta = load_model_and_meta(model_name, dir_str)

    feats = extract_features(iq, fs=fs).reshape(1, -1)
    probs_arr = model.predict_proba(feats)[0]
    classes = list(model.classes_)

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
    if model_name == "random_forest" and hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        ranked = sorted(
            zip(FEATURE_NAMES, importances, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:6]
        top_features = [(name, round(float(imp), 4)) for name, imp in ranked]

    warnings: list[str] = []
    sig_metrics = compute_signal_metrics(iq, fs=fs)
    if sig_metrics.snr_db is not None and sig_metrics.snr_db < -10.0:
        warnings.append("Estimated SNR is below the training range (-10 to 20 dB).")
    if fs < 500_000.0 or fs > 2_000_000.0:
        warnings.append("Sample rate is outside the primary training range (0.5-2.0 MHz).")
    if len(iq) < 2048:
        warnings.append("Short capture (< 2048 samples) may reduce classification stability.")
    if confidence < 0.50:
        warnings.append("Low classification confidence (< 50%).")

    return ClassificationResult(
        model=model_name,
        predicted=predicted,
        confidence=confidence,
        probabilities=probabilities,
        top_features=top_features,
        warnings=warnings,
    )
