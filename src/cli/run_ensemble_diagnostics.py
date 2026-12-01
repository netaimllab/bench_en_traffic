from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import read_yaml
from src.common.io import read_table, write_table


def _xgboost_tree_matrix(model: Any, n_features: int) -> np.ndarray:
    rows: list[np.ndarray] = []
    for dumped_tree in model.get_booster().get_dump(dump_format="json", with_stats=True):
        root = json.loads(dumped_tree)
        importance = np.zeros(n_features, dtype=float)

        def visit(node: dict[str, Any]) -> None:
            split = node.get("split")
            if split is not None:
                token = str(split)
                if token.startswith("f"):
                    token = token[1:]
                try:
                    feature_index = int(token)
                except ValueError:
                    feature_index = -1
                if 0 <= feature_index < n_features:
                    importance[feature_index] += float(node.get("gain", 0.0))
            for child in node.get("children", []):
                visit(child)

        visit(root)
        rows.append(importance)
    return np.vstack(rows) if rows else np.empty((0, n_features), dtype=float)


def _lightgbm_tree_matrix(model: Any, n_features: int) -> np.ndarray:
    rows: list[np.ndarray] = []
    for tree in model.booster_.dump_model().get("tree_info", []):
        importance = np.zeros(n_features, dtype=float)

        def visit(node: dict[str, Any]) -> None:
            if "split_feature" in node:
                feature_index = int(node["split_feature"])
                if 0 <= feature_index < n_features:
                    importance[feature_index] += float(node.get("split_gain", 0.0))
                visit(node.get("left_child", {}))
                visit(node.get("right_child", {}))

        visit(tree.get("tree_structure", {}))
        rows.append(importance)
    return np.vstack(rows) if rows else np.empty((0, n_features), dtype=float)


def tree_importance_matrix(model: Any, model_family: str, n_features: int) -> np.ndarray:
    """Return per-tree feature importances: impurity-based scores for RF or split gains for boosters."""
    family = str(model_family).lower()
    if family == "random_forest":
        rows = [np.asarray(tree.feature_importances_, dtype=float) for tree in model.estimators_]
        return np.vstack(rows) if rows else np.empty((0, n_features), dtype=float)
    if family == "xgboost":
        return _xgboost_tree_matrix(model, n_features)
    if family == "lightgbm":
        return _lightgbm_tree_matrix(model, n_features)
    return np.empty((0, n_features), dtype=float)


def summarize_tree_importance_matrix(
    matrix: np.ndarray,
    *,
    top_k: int = 10,
) -> dict[str, float]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Tree-importance matrix must be non-empty and two-dimensional")
    finite = np.where(np.isfinite(matrix), matrix, 0.0)
    row_sums = finite.sum(axis=1, keepdims=True)
    valid = row_sums[:, 0] > 0
    normalized = finite[valid] / row_sums[valid]
    if normalized.shape[0] == 0:
        raise ValueError("No tree has positive feature importance")

    ensemble = normalized.mean(axis=0)
    ensemble_norm = np.linalg.norm(ensemble)
    tree_norms = np.linalg.norm(normalized, axis=1)
    cosine = (normalized @ ensemble) / np.maximum(tree_norms * ensemble_norm, 1e-12)

    k = min(int(top_k), normalized.shape[1])
    ensemble_top = set(np.argsort(ensemble)[-k:])
    topk_jaccard = []
    for row in normalized:
        tree_top = set(np.argsort(row)[-k:])
        topk_jaccard.append(len(tree_top & ensemble_top) / len(tree_top | ensemble_top))

    eps = 1e-12
    ensemble_entropy = -float(np.sum(ensemble * np.log(ensemble + eps)))
    if normalized.shape[1] > 1:
        ensemble_entropy /= float(np.log(normalized.shape[1]))
    tree_entropy = -np.sum(normalized * np.log(normalized + eps), axis=1)
    if normalized.shape[1] > 1:
        tree_entropy = tree_entropy / np.log(normalized.shape[1])

    return {
        "n_trees_total": float(matrix.shape[0]),
        "n_trees_with_splits": float(normalized.shape[0]),
        "mean_feature_importance_variance": float(np.var(normalized, axis=0).mean()),
        "mean_cosine_to_ensemble": float(np.mean(cosine)),
        "mean_topk_jaccard_to_ensemble": float(np.mean(topk_jaccard)),
        "ensemble_importance_entropy": float(ensemble_entropy),
        "mean_tree_importance_entropy": float(np.mean(tree_entropy)),
    }


DIAGNOSTIC_METRICS = [
    "mean_feature_importance_variance",
    "mean_cosine_to_ensemble",
    "mean_topk_jaccard_to_ensemble",
    "ensemble_importance_entropy",
    "mean_tree_importance_entropy",
]


def build_ensemble_stability_association(
    diagnostics: pd.DataFrame,
    stability: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Link run-pair EDI to the mean structural diagnostics of both ensembles."""
    if diagnostics.empty or stability.empty:
        return pd.DataFrame(), pd.DataFrame()
    required = {
        "run_id_t1",
        "run_id_t2",
        "dataset_id",
        "protocol_id",
        "model_name",
        "edi",
    }
    if not required.issubset(stability.columns):
        return pd.DataFrame(), pd.DataFrame()
    selected = stability.copy()
    if "method" in selected.columns:
        selected = selected[selected["method"].astype(str) == "shap"].copy()
    selected = selected[selected["edi"].notna()].copy()
    selected["run_id_t1_base"] = selected["run_id_t1"].astype(str).str.replace(
        r"::(train|test)$", "", regex=True
    )
    selected["run_id_t2_base"] = selected["run_id_t2"].astype(str).str.replace(
        r"::(train|test)$", "", regex=True
    )
    pair_keys = [
        "dataset_id",
        "protocol_id",
        "model_name",
        "run_id_t1_base",
        "run_id_t2_base",
    ]
    pair_edi = selected.groupby(pair_keys, as_index=False)["edi"].mean()

    diagnostic_columns = ["run_id", "model_family", *DIAGNOSTIC_METRICS]
    left = diagnostics[diagnostic_columns].add_suffix("_t1")
    right = diagnostics[diagnostic_columns].add_suffix("_t2")
    linked = pair_edi.merge(
        left,
        left_on="run_id_t1_base",
        right_on="run_id_t1",
        how="inner",
        validate="many_to_one",
    ).merge(
        right,
        left_on="run_id_t2_base",
        right_on="run_id_t2",
        how="inner",
        validate="many_to_one",
    )
    if linked.empty:
        return linked, pd.DataFrame()
    same_family = linked["model_family_t1"].astype(str).eq(
        linked["model_family_t2"].astype(str)
    )
    linked = linked[same_family].copy()
    if linked.empty:
        return linked, pd.DataFrame()
    linked["model_family"] = linked["model_family_t1"].astype(str)
    for metric in DIAGNOSTIC_METRICS:
        linked[f"pair_mean_{metric}"] = linked[
            [f"{metric}_t1", f"{metric}_t2"]
        ].mean(axis=1)

    association_rows: list[dict[str, Any]] = []
    for keys, group in linked.groupby(
        ["dataset_id", "model_name", "model_family", "protocol_id"], sort=True
    ):
        for metric in DIAGNOSTIC_METRICS:
            metric_column = f"pair_mean_{metric}"
            values = group[[metric_column, "edi"]].dropna()
            if (
                len(values) < 3
                or values[metric_column].nunique() < 2
                or values["edi"].nunique() < 2
            ):
                rho = np.nan
                status = "insufficient_variation"
            else:
                rho = float(spearmanr(values[metric_column], values["edi"]).statistic)
                status = "descriptive_run_pair_association"
            association_rows.append(
                {
                    "dataset_id": keys[0],
                    "model_name": keys[1],
                    "model_family": keys[2],
                    "protocol_id": keys[3],
                    "diagnostic_metric": metric,
                    "n_run_pairs": int(len(values)),
                    "spearman_rho_with_edi": rho,
                    "status": status,
                }
            )
    return linked, pd.DataFrame(association_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantify intra-ensemble structural feature-importance dispersion"
    )
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    experiment = read_yaml(args.config)
    dataset = read_yaml(experiment["dataset_config"])
    output_root = Path(experiment.get("output_root", ".")).resolve()
    predictive_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    if not predictive_path.exists():
        raise FileNotFoundError(f"Missing predictive metrics: {predictive_path}")
    predictive = read_table(predictive_path)
    n_features = len(dataset.get("feature_policy", {}).get("include", []))
    if n_features <= 0:
        raise ValueError("Ensemble diagnostics require an explicit feature_policy.include")

    rows: list[dict[str, Any]] = []
    for _, run in predictive.iterrows():
        model_family = str(run.get("model_family", run["model_name"]))
        if model_family not in {"random_forest", "xgboost", "lightgbm"}:
            continue
        run_id = str(run["run_id"])
        model_path = output_root / "artifacts" / "models" / f"{run_id}.joblib"
        if not model_path.exists():
            continue
        model = joblib.load(model_path)
        matrix = tree_importance_matrix(model, model_family, n_features)
        summary = summarize_tree_importance_matrix(matrix, top_k=10)
        row = {
            "run_id": run_id,
            "dataset_id": run.get("dataset_id"),
            "protocol_id": run.get("protocol_id"),
            "config_id": run.get("config_id"),
            "model_name": run.get("model_name"),
            "model_family": model_family,
            "seed": run.get("seed"),
            "bootstrap": getattr(model, "bootstrap", np.nan),
            "max_samples": getattr(model, "max_samples", np.nan),
            "max_depth": getattr(model, "max_depth", np.nan),
            "configured_n_estimators": getattr(model, "n_estimators", np.nan),
        }
        row.update(summary)
        rows.append(row)

    output_path = output_root / "results" / "tables" / "ensemble_diagnostics.csv"
    diagnostics = pd.DataFrame(rows)
    write_table(diagnostics, output_path)
    if not diagnostics.empty:
        summary = diagnostics.groupby(
            ["dataset_id", "model_name", "model_family", "protocol_id"],
            as_index=False,
        )[DIAGNOSTIC_METRICS].mean()
    else:
        summary = pd.DataFrame()
    write_table(
        summary,
        output_root / "results" / "tables" / "ensemble_diagnostics_by_protocol.csv",
    )

    stability_path = output_root / "results" / "tables" / "stability_metrics.csv"
    if stability_path.exists():
        linked, association = build_ensemble_stability_association(
            diagnostics,
            read_table(stability_path),
        )
    else:
        linked, association = pd.DataFrame(), pd.DataFrame()
    write_table(
        linked,
        output_root / "results" / "tables" / "ensemble_dispersion_stability.csv",
    )
    write_table(
        association,
        output_root / "results" / "tables" / "ensemble_dispersion_edi_association.csv",
    )
    print(f"Saved ensemble diagnostics to {output_path}")


if __name__ == "__main__":
    main()
