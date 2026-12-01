from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.cli.run_ensemble_diagnostics import (
    build_ensemble_stability_association,
    summarize_tree_importance_matrix,
    tree_importance_matrix,
)


def test_random_forest_ensemble_diagnostics_are_bounded() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 8))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=12, max_depth=5, random_state=3).fit(x, y)

    matrix = tree_importance_matrix(model, "random_forest", n_features=8)
    summary = summarize_tree_importance_matrix(matrix, top_k=4)

    assert matrix.shape == (12, 8)
    assert summary["n_trees_total"] == 12
    assert summary["mean_feature_importance_variance"] >= 0.0
    assert 0.0 <= summary["mean_cosine_to_ensemble"] <= 1.0
    assert 0.0 <= summary["mean_topk_jaccard_to_ensemble"] <= 1.0
    assert 0.0 <= summary["ensemble_importance_entropy"] <= 1.0


def test_build_ensemble_stability_association_aggregates_classes_per_run_pair() -> None:
    diagnostics = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "model_family": "random_forest",
                "mean_feature_importance_variance": value,
                "mean_cosine_to_ensemble": 1.0 - value,
                "mean_topk_jaccard_to_ensemble": 0.8,
                "ensemble_importance_entropy": 0.5,
                "mean_tree_importance_entropy": 0.4,
            }
            for run_id, value in (("a", 0.1), ("b", 0.2), ("c", 0.3), ("d", 0.4))
        ]
    )
    stability = pd.DataFrame(
        [
            {
                "dataset_id": "toy",
                "protocol_id": "S3_rolling_window",
                "model_name": "rf",
                "method": "shap",
                "run_id_t1": left,
                "run_id_t2": right,
                "class_id": class_id,
                "edi": edi,
            }
            for left, right, edi in (("a", "b", 0.1), ("b", "c", 0.2), ("c", "d", 0.3))
            for class_id in (0, 1)
        ]
    )

    linked, association = build_ensemble_stability_association(diagnostics, stability)

    assert len(linked) == 3
    assert linked.iloc[0]["edi"] == 0.1
    variance = association[
        association["diagnostic_metric"] == "mean_feature_importance_variance"
    ].iloc[0]
    assert variance["n_run_pairs"] == 3
    assert variance["spearman_rho_with_edi"] == 1.0


def test_build_ensemble_stability_association_rejects_cross_family_pairs() -> None:
    diagnostics = pd.DataFrame(
        [
            {
                "run_id": "rf-run",
                "model_family": "random_forest",
                "mean_feature_importance_variance": 0.1,
                "mean_cosine_to_ensemble": 0.9,
                "mean_topk_jaccard_to_ensemble": 0.8,
                "ensemble_importance_entropy": 0.5,
                "mean_tree_importance_entropy": 0.4,
            },
            {
                "run_id": "xgb-run",
                "model_family": "xgboost",
                "mean_feature_importance_variance": 0.2,
                "mean_cosine_to_ensemble": 0.8,
                "mean_topk_jaccard_to_ensemble": 0.7,
                "ensemble_importance_entropy": 0.6,
                "mean_tree_importance_entropy": 0.5,
            },
        ]
    )
    stability = pd.DataFrame(
        [
            {
                "dataset_id": "toy",
                "protocol_id": "S3_rolling_window",
                "model_name": "invalid-mixed-pair",
                "method": "shap",
                "run_id_t1": "rf-run",
                "run_id_t2": "xgb-run",
                "class_id": 0,
                "edi": 0.2,
            }
        ]
    )

    linked, association = build_ensemble_stability_association(diagnostics, stability)

    assert linked.empty
    assert association.empty
