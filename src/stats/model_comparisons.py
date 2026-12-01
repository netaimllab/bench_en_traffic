"""Configuration-level paired model comparisons for stability metrics."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src.stats.reporting import DESCRIPTIVE_STATUS, INFERENCE_UNIT

from src.stats.tests import paired_rank_biserial


CONFIGURATION_PAIR_COLUMNS = [
    "method",
    "protocol_id",
    "pair_type",
    "config_id_t1",
    "config_id_t2",
]
RUN_PAIR_COLUMNS = ["run_id_t1", "run_id_t2"]
PAIR_MATCH_COLUMNS = CONFIGURATION_PAIR_COLUMNS + ["seed_pair", "class_id"]


def aggregate_configuration_pairs(
    stability: pd.DataFrame,
    *,
    metric_col: str,
) -> pd.DataFrame:
    """Average class rows within run pairs, then run pairs within configs."""
    required = {
        *CONFIGURATION_PAIR_COLUMNS,
        *RUN_PAIR_COLUMNS,
        "model_name",
        metric_col,
    }
    missing = sorted(required - set(stability.columns))
    if missing:
        raise ValueError(f"Missing model-comparison columns: {missing}")

    selected = stability[
        CONFIGURATION_PAIR_COLUMNS
        + ["model_name"]
        + RUN_PAIR_COLUMNS
        + (["class_id"] if "class_id" in stability.columns else [])
        + [metric_col]
    ].copy()
    selected[metric_col] = pd.to_numeric(selected[metric_col], errors="coerce")
    selected = selected.dropna(subset=[metric_col])

    run_pair_group = CONFIGURATION_PAIR_COLUMNS + ["model_name"] + RUN_PAIR_COLUMNS
    aggregations: dict[str, tuple[str, str]] = {
        "run_pair_mean": (metric_col, "mean"),
        "n_measurement_rows": (metric_col, "size"),
    }
    if "class_id" in selected.columns:
        aggregations["n_classes"] = ("class_id", "nunique")
    run_pairs = selected.groupby(run_pair_group, as_index=False).agg(**aggregations)

    config_group = CONFIGURATION_PAIR_COLUMNS + ["model_name"]
    configs = run_pairs.groupby(config_group, as_index=False).agg(
        metric_value=("run_pair_mean", "mean"),
        n_run_pairs=("run_pair_mean", "size"),
        n_measurement_rows=("n_measurement_rows", "sum"),
    )
    if "n_classes" in run_pairs.columns:
        class_support = run_pairs.groupby(config_group, as_index=False).agg(
            min_classes_per_run_pair=("n_classes", "min"),
            max_classes_per_run_pair=("n_classes", "max"),
        )
        configs = configs.merge(class_support, on=config_group, validate="one_to_one")
    return configs


def paired_model_comparisons(
    stability: pd.DataFrame,
    *,
    metric_col: str,
    paired_min_n: int = 4,
    n_permutations: int = 5000,
    seed: int = 42,
    exact_max_pairs: int = 16,
) -> pd.DataFrame:
    """Compare models on pairwise-common classes using configs as descriptive summaries.

    For each model pair, EDI rows are aligned by temporal configuration,
    seed pair, and class. Common-class differences are averaged within each
    seed pair and then across seed pairs in a configuration. This keeps the
    temporal configuration pair as a summary unit without allowing
    model-specific correct-class coverage to change the comparison target.
    """
    # Legacy test-tuning arguments are retained for call compatibility only.
    required = {*PAIR_MATCH_COLUMNS, "model_name", metric_col}
    missing = sorted(required - set(stability.columns))
    if missing:
        raise ValueError(f"Missing matched model-comparison columns: {missing}")

    selected = stability[PAIR_MATCH_COLUMNS + ["model_name", metric_col]].copy()
    selected[metric_col] = pd.to_numeric(selected[metric_col], errors="coerce")
    selected = selected.dropna(subset=[metric_col, "seed_pair", "class_id"])
    identity = PAIR_MATCH_COLUMNS + ["model_name"]
    duplicates = selected.duplicated(identity, keep=False)
    if duplicates.any():
        example = selected.loc[duplicates, identity].head(5).to_dict("records")
        raise ValueError(f"Duplicate matched model-comparison rows: {example}")

    rows: list[dict[str, object]] = []

    for method_name, method_df in selected.groupby("method", sort=True):
        model_names = sorted(method_df["model_name"].astype(str).unique())
        for model_a, model_b in combinations(model_names, 2):
            a = method_df.loc[
                method_df["model_name"].eq(model_a),
                PAIR_MATCH_COLUMNS + [metric_col],
            ].rename(columns={metric_col: "value_a"})
            b = method_df.loc[
                method_df["model_name"].eq(model_b),
                PAIR_MATCH_COLUMNS + [metric_col],
            ].rename(columns={metric_col: "value_b"})
            matched = a.merge(b, on=PAIR_MATCH_COLUMNS, validate="one_to_one")
            if matched.empty:
                continue

            seed_pair_means = matched.groupby(
                CONFIGURATION_PAIR_COLUMNS + ["seed_pair"], as_index=False
            ).agg(
                value_a=("value_a", "mean"),
                value_b=("value_b", "mean"),
                n_common_classes=("class_id", "nunique"),
            )
            merged = seed_pair_means.groupby(
                CONFIGURATION_PAIR_COLUMNS, as_index=False
            ).agg(
                value_a=("value_a", "mean"),
                value_b=("value_b", "mean"),
                n_matched_seed_pairs=("seed_pair", "nunique"),
                min_common_classes_per_seed_pair=("n_common_classes", "min"),
                max_common_classes_per_seed_pair=("n_common_classes", "max"),
                n_common_class_seed_rows=("n_common_classes", "sum"),
            )
            n_pairs = int(len(merged))
            if n_pairs < 2:
                continue

            aa = merged["value_a"].to_numpy(dtype=float)
            bb = merged["value_b"].to_numpy(dtype=float)
            rows.append(
                {
                    "method": str(method_name),
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric_col,
                    "inference_unit": INFERENCE_UNIT,
                    "reporting_status": DESCRIPTIVE_STATUS,
                    "summary_unit": "temporal_configuration_pair",
                    "support_matching": "pairwise_common_class_within_seed_pair",
                    "n_pairs": n_pairs,
                    "n_configuration_pairs": n_pairs,
                    "n_run_pairs_a": int(merged["n_matched_seed_pairs"].sum()),
                    "n_run_pairs_b": int(merged["n_matched_seed_pairs"].sum()),
                    "n_matched_seed_pairs": int(merged["n_matched_seed_pairs"].sum()),
                    "min_common_classes_per_seed_pair": int(
                        merged["min_common_classes_per_seed_pair"].min()
                    ),
                    "max_common_classes_per_seed_pair": int(
                        merged["max_common_classes_per_seed_pair"].max()
                    ),
                    "n_common_class_seed_rows": int(
                        merged["n_common_class_seed_rows"].sum()
                    ),
                    "permutation_mode": "not_performed",
                    "perm_p": float("nan"),
                    "wilcoxon_p": float("nan"),
                    "paired_rank_biserial": paired_rank_biserial(aa, bb),
                    "mean_a": float(np.mean(aa)),
                    "mean_b": float(np.mean(bb)),
                    "mean_difference_a_minus_b": float(np.mean(aa - bb)),
                    "stat_note": DESCRIPTIVE_STATUS,
                    "perm_p_holm": float("nan"),
                    "wilcoxon_p_holm": float("nan"),
                }
            )
    return pd.DataFrame(rows)
