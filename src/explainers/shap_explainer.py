from __future__ import annotations

from typing import Any

import numpy as np


def _normalize_shap_shape(values: Any, n_samples: int, n_features: int = 0) -> np.ndarray:
    """Keep single-output arrays as (samples, features).

    For multiclass output, stack per-class arrays or reorder a three-dimensional
    array to (samples, classes, features). Use the feature count when provided.
    """
    if isinstance(values, list):
        # List of per-class arrays: each (n_samples, n_features)
        arr = np.stack(values, axis=1)  # -> (n_samples, n_classes, n_features)
        return arr

    arr = np.asarray(values)
    if arr.ndim == 2:
        return arr  # Single output: (samples, features).

    if arr.ndim == 3:
        # Use n_features to disambiguate axis order when available
        if n_features > 0:
            if arr.shape[2] == n_features:
                # The last axis already represents features.
                return arr
            elif arr.shape[1] == n_features:
                # Feature axis before the output-class axis.
                return np.moveaxis(arr, 2, 1)  # -> (n_samples, n_classes, n_features)
            elif arr.shape[0] == n_features:
                # Move the feature axis from first to last.
                return np.moveaxis(arr, 0, 2)

        # If the feature count is unknown, use the sample count to locate the sample axis.
        if arr.shape[0] == n_samples and arr.shape[1] != n_samples:
            return arr
        elif arr.shape[1] == n_samples and arr.shape[0] != n_samples:
            return np.moveaxis(arr, 0, 1)
        else:
            return np.moveaxis(arr, 0, 1)

    raise ValueError(f"Unsupported SHAP array shape {arr.shape}; expected 2D or 3D.")


def _linear_shap_for_logistic(
    model: Any, x: np.ndarray, *, background: np.ndarray | None = None,
) -> np.ndarray:
    import shap

    bg = background if background is not None else x

    # Limit the rows passed to LinearExplainer. Its masker can subsample them further.
    _LINEAR_BG_CAP = 1000
    if bg.shape[0] > _LINEAR_BG_CAP:
        rng = np.random.default_rng(42)
        idx = rng.choice(bg.shape[0], _LINEAR_BG_CAP, replace=False)
        bg = bg[idx]

    # For a calibrated wrapper, average the underlying estimators' attributions,
    # not attributions to the calibrated probabilities. The benchmark LR is uncalibrated.
    if hasattr(model, "calibrated_classifiers_"):
        fold_values = []
        for calibrated in model.calibrated_classifiers_:
            base = getattr(calibrated, "estimator", None)
            if base is None:
                continue
            raw = shap.LinearExplainer(base, bg).shap_values(x)
            fold_values.append(_normalize_shap_shape(raw, n_samples=x.shape[0], n_features=x.shape[1]))
        if fold_values:
            return np.mean(np.stack(fold_values, axis=0), axis=0)

    raw = shap.LinearExplainer(model, bg).shap_values(x)
    return _normalize_shap_shape(raw, n_samples=x.shape[0], n_features=x.shape[1])


def compute_shap_values(
    model: Any, x: np.ndarray, model_type: str, *, background: np.ndarray | None = None,
) -> np.ndarray:
    try:
        import shap
    except Exception as exc:
        raise RuntimeError("shap is required for SHAP explanations") from exc

    kind = model_type.lower()
    if kind in {"xgboost", "lightgbm", "random_forest"}:
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        values = explainer.shap_values(x)
    elif kind == "logistic_regression":
        return _linear_shap_for_logistic(model, x, background=background)
    else:
        bg = background if background is not None else x
        explainer = shap.Explainer(model, bg)
        values = explainer(x).values

    return _normalize_shap_shape(values, n_samples=x.shape[0], n_features=x.shape[1])
