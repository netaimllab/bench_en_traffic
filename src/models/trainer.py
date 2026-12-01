from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src.metrics.predictive import compute_predictive_metrics


@dataclass
class TrainResult:
    model_name: str
    metrics: dict[str, float]
    report: str


def _resolve_model_n_jobs(default: int = 1) -> int:
    raw = os.getenv("NETXAI_MODEL_N_JOBS", "").strip()
    if not raw:
        return int(default)
    try:
        value = int(raw)
    except ValueError:
        return int(default)
    if value == 0:
        return int(default)
    return int(value)


def _build_model(model_name: str, params: dict[str, Any], seed: int):
    name = model_name.lower()

    if name == "random_forest":
        defaults = {
            "n_estimators": 300,
            "max_depth": None,
            "n_jobs": _resolve_model_n_jobs(),
            "random_state": seed,
        }
        defaults.update(params)
        return RandomForestClassifier(**defaults)

    if name == "logistic_regression":
        params = dict(params)
        params.pop("use_calibration", None)
        params.pop("calibration_method", None)
        params.pop("calibration_cv", None)
        params.pop("multi_class", None)
        defaults = {
            "C": 1.0,
            "solver": "saga",
            "max_iter": 1000,
            "random_state": seed,
        }
        defaults.update(params)
        return LogisticRegression(**defaults)

    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise RuntimeError("xgboost is required for model_name='xgboost'") from exc

        defaults = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "multi:softprob",
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": _resolve_model_n_jobs(),
        }
        defaults.update(params)
        return XGBClassifier(**defaults)

    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except Exception as exc:
            raise RuntimeError("lightgbm is required for model_name='lightgbm'") from exc

        defaults = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 64,
            "random_state": seed,
            "n_jobs": _resolve_model_n_jobs(),
            "objective": "multiclass",
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)

    if name == "mlp":
        from src.models.torch_mlp import TorchMLPClassifier

        defaults = {"random_state": seed}
        defaults.update(params)
        return TorchMLPClassifier(**defaults)

    raise ValueError(f"Unsupported model_name '{model_name}'")


def train_and_evaluate(
    *,
    model_name: str,
    model_params: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> tuple[Any, TrainResult, np.ndarray, np.ndarray | None]:
    params = dict(model_params)
    model = _build_model(model_name, params, seed)

    if model_name.lower() == "logistic_regression" and bool(params.get("use_calibration", True)):
        classes, counts = np.unique(y_train, return_counts=True)
        min_count = int(counts.min()) if len(classes) > 0 else 0
        if min_count >= 2:
            cv = min(int(params.get("calibration_cv", 3)), min_count)
            method = str(params.get("calibration_method", "isotonic"))
            model = CalibratedClassifierCV(model, method=method, cv=cv)

    if hasattr(model, "fit_with_validation"):
        model.fit_with_validation(x_train, y_train, x_val, y_val)
    else:
        model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None

    classes = np.asarray(model.classes_) if hasattr(model, "classes_") else np.unique(y_train)
    known_mask = np.isin(y_test, classes)

    n_test_total = int(len(y_test))
    n_test_eval = int(known_mask.sum())
    n_test_excluded = int(n_test_total - n_test_eval)

    if n_test_eval > 0:
        y_true_eval = y_test[known_mask]
        y_pred_eval = y_pred[known_mask]
        y_prob_eval = y_prob[known_mask] if y_prob is not None else None
        metrics = compute_predictive_metrics(
            y_true=y_true_eval,
            y_pred=y_pred_eval,
            y_prob=y_prob_eval,
            class_labels=np.asarray(classes),
        )
        report = classification_report(y_true_eval, y_pred_eval, digits=4, zero_division=0)
    else:
        metrics = {
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "auroc_ovr": float("nan"),
            "auroc_ovr_n_classes": 0.0,
            "ece": float("nan"),
            "brier": float("nan"),
        }
        report = "No evaluable test samples: all test labels were unseen during training."

    metrics["n_test_total"] = float(n_test_total)
    metrics["n_test_eval"] = float(n_test_eval)
    metrics["n_test_excluded_unseen"] = float(n_test_excluded)
    metrics["excluded_unseen_fraction"] = float(n_test_excluded / max(n_test_total, 1))

    return model, TrainResult(model_name=model_name, metrics=metrics, report=report), y_pred, y_prob


def save_model(model: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, p)
