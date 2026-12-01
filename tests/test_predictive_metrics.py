from __future__ import annotations

import numpy as np

from src.metrics.predictive import compute_predictive_metrics


def test_predictive_metrics_support_non_contiguous_labels() -> None:
    # Probabilities correspond to classes [10, 20] in that exact order.
    y_true = np.array([10, 20, 10, 20])
    y_pred = np.array([10, 20, 20, 20])
    y_prob = np.array(
        [
            [0.90, 0.10],
            [0.10, 0.90],
            [0.20, 0.80],
            [0.05, 0.95],
        ],
        dtype=float,
    )

    metrics = compute_predictive_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_labels=np.array([10, 20]),
    )

    assert np.isfinite(metrics["ece"])
    assert np.isfinite(metrics["brier"])
    assert np.isfinite(metrics["auroc_ovr"])
    assert metrics["auroc_ovr_n_classes"] == 2


def test_multiclass_auroc_skips_absent_model_classes_without_warning() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
        ]
    )

    metrics = compute_predictive_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_labels=np.array([0, 1, 2]),
    )

    assert metrics["auroc_ovr"] == 1.0
    assert metrics["auroc_ovr_n_classes"] == 2
