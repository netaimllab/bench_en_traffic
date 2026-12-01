from __future__ import annotations

from typing import Any

import numpy as np

from src.metrics.stability import tko_at_k


def shuffled_rank_correlation(rank_a: list[str], rank_b: list[str], k: int = 10) -> float:
    return tko_at_k(rank_a, rank_b, k=k)


def attribution_ratio(trained_abs_attr: np.ndarray, randomized_abs_attr: np.ndarray) -> float:
    num = float(np.mean(np.abs(trained_abs_attr)))
    den = float(np.mean(np.abs(randomized_abs_attr)))
    if den == 0:
        return float("inf")
    return num / den


def perturbation_faithfulness(
    model: Any,
    x: np.ndarray,
    attributions: np.ndarray,
    *,
    top_k: int = 5,
    baseline_value: float = 0.0,
    metric: str = "accuracy",
) -> dict[str, float]:
    """Compare predictions after masking high- and low-ranked features.

    For each sample, mask the top-k most important features (by |attribution|)
    and the bottom-k, then compare prediction change. If explanations are faithful,
    masking top-k should degrade predictions more than masking bottom-k.

    Args:
        model: Fitted classifier with .predict_proba() method.
        x: Input samples, shape (n_samples, n_features).
        attributions: Per-sample attributions, shape (n_samples, n_features).
        top_k: Number of top/bottom features to mask.
        baseline_value: Value to use for masked features (default: 0.0).
        metric: "accuracy" measures the fraction of predictions that change,
            not accuracy against ground truth. "prob_drop" measures the mean
            decrease in probability for the originally predicted class.

    Returns:
        Dictionary with top_k_drop, bottom_k_drop, and faithfulness_ratio.
    """
    n_samples, n_features = x.shape
    k = min(top_k, n_features)

    # Original predictions
    proba_orig = model.predict_proba(x)
    pred_orig = np.argmax(proba_orig, axis=1)
    conf_orig = proba_orig[np.arange(n_samples), pred_orig]

    # Mask top-k features (highest |attribution|)
    importance_order = np.argsort(-np.abs(attributions), axis=1)  # descending
    x_mask_top = x.copy()
    for i in range(n_samples):
        x_mask_top[i, importance_order[i, :k]] = baseline_value
    proba_top = model.predict_proba(x_mask_top)
    pred_top = np.argmax(proba_top, axis=1)
    conf_top = proba_top[np.arange(n_samples), pred_orig]

    # Mask bottom-k features (lowest |attribution|)
    x_mask_bot = x.copy()
    for i in range(n_samples):
        x_mask_bot[i, importance_order[i, -k:]] = baseline_value
    proba_bot = model.predict_proba(x_mask_bot)
    pred_bot = np.argmax(proba_bot, axis=1)
    conf_bot = proba_bot[np.arange(n_samples), pred_orig]

    if metric == "accuracy":
        top_k_drop = float(np.mean(pred_orig != pred_top))
        bottom_k_drop = float(np.mean(pred_orig != pred_bot))
    else:  # prob_drop
        top_k_drop = float(np.mean(conf_orig - conf_top))
        bottom_k_drop = float(np.mean(conf_orig - conf_bot))

    ratio = top_k_drop / max(bottom_k_drop, 1e-10)
    return {
        "top_k_drop": top_k_drop,
        "bottom_k_drop": bottom_k_drop,
        "faithfulness_ratio": ratio,
        "k": k,
        "n_samples": n_samples,
        "metric": metric,
    }
