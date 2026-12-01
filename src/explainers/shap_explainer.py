from __future__ import annotations

from typing import Any

import numpy as np


def _normalize_shap_shape(values: Any, n_samples: int, n_features: int = 0) -> np.ndarray:
    """Normalize SHAP output to (n_samples, n_classes, n_features) or (n_samples, n_features).

    SHAP versions and explainer types return different axis orders:
    - TreeExplainer.shap_values() (older SHAP): list of (n_samples, n_features), one per class
    - TreeExplainer.shap_values() (SHAP >=0.42): ndarray (n_samples, n_features, n_classes)
    - LinearExplainer.shap_values(): list of (n_samples, n_features) or ndarray
    - Explainer.__call__().values: (n_samples, n_features) or (n_samples, n_classes, n_features)

    We normalize to (n_samples, n_classes, n_features) for downstream processing.
    """
    if isinstance(values, list):
        # List of per-class arrays: each (n_samples, n_features)
        arr = np.stack(values, axis=1)  # -> (n_samples, n_classes, n_features)
        return arr

    arr = np.asarray(values)
    if arr.ndim == 2:
        return arr  # (n_samples, n_features) — binary or single-output

    if arr.ndim == 3:
        # Use n_features to disambiguate axis order when available
        if n_features > 0:
            if arr.shape[2] == n_features:
                # (n_samples, n_classes, n_features) — already correct
                return arr
            elif arr.shape[1] == n_features:
                # (n_samples, n_features, n_classes) — SHAP >=0.42 TreeExplainer format
                return np.moveaxis(arr, 2, 1)  # -> (n_samples, n_classes, n_features)
            elif arr.shape[0] == n_features:
                # (n_features, n_samples, n_classes) — unlikely but handle
                return np.moveaxis(arr, 0, 2)

        # Fallback: use n_samples to guess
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

    # LinearExplainer only needs background for mean/covariance baseline.
    # Cap to 1000 samples — sufficient for stable baseline, avoids O(n^2) covariance on large backgrounds.
    _LINEAR_BG_CAP = 1000
    if bg.shape[0] > _LINEAR_BG_CAP:
        rng = np.random.default_rng(42)
        idx = rng.choice(bg.shape[0], _LINEAR_BG_CAP, replace=False)
        bg = bg[idx]

    # CalibratedClassifierCV wraps one estimator per CV fold.
    # For compatibility with LinearExplainer, compute fold-level SHAP values
    # on the underlying linear estimators and average them.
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
