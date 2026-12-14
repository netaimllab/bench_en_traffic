#!/usr/bin/env python3
"""Build aggregate tables from the calibrated benchmark results."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CORE_ROOTS = {
    "tls_year22": "tls_year22_ediq95",
    "quicext25": "quicext25_ediq95",
    "quic22": "quic22_ediq95",
}
S1 = "S1_in_time"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table(root: Path, name: str) -> tuple[pd.DataFrame, Path]:
    path = root / "results" / "tables" / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path), path


def build_mlp_protocol_table(
    predictive: pd.DataFrame,
    stability: pd.DataFrame,
    roles: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize IG class rows separately from PI run-pair measurements."""
    ig = stability.loc[stability["method"].eq("integrated_gradients")].copy()
    if ig.empty:
        raise ValueError("MLP stability evidence contains no Integrated Gradients rows")
    if not np.isfinite(ig[["edi", "spearman_rho"]].to_numpy(dtype=float)).all():
        raise ValueError("IG EDI and Spearman values must be finite")
    if ig["class_id"].isna().any():
        raise ValueError("IG stability rows must identify their class")
    if set(ig["protocol_id"]) != set(predictive["protocol_id"]):
        raise ValueError("IG and predictive protocol coverage differ")

    result = predictive.groupby("protocol_id", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        n_classifier_runs=("run_id", "nunique"),
    ).merge(
        ig.groupby("protocol_id", as_index=False).agg(
            mean_ig_edi=("edi", "mean"),
            mean_ig_spearman=("spearman_rho", "mean"),
            n_ig_class_rows=("edi", "size"),
        ),
        on="protocol_id",
        validate="one_to_one",
    ).sort_values("protocol_id")
    expected = set()
    for run in predictive.itertuples(index=False):
        expected.add((run.run_id, run.protocol_id, "test"))
        if run.protocol_id == "S2_forward_time":
            expected.add((run.run_id, run.protocol_id, "train"))
    identity = ["run_id", "protocol_id", "role"]
    if roles.duplicated(identity).any() or set(map(tuple, roles[identity].to_numpy())) != expected:
        raise ValueError("IG diagnostics must cover each test endpoint and each S2 training endpoint once")
    if not roles["steps"].eq(256).all():
        raise ValueError("Unexpected IG integration budget")
    diagnostics = roles.groupby("protocol_id", as_index=False).agg(
        ig_steps=("steps", "first"), n_roles=("role", "size"),
        sampled_attributions=("n_sampled", "sum"), repeated_samples=("repeatability_n_samples", "sum"),
        max_mean_completeness_error=("mean_completeness_error", "max"),
        max_completeness_error=("max_completeness_error", "max"),
        max_repeatability_difference=("repeatability_max_abs_difference", "max"),
    )
    return result.merge(diagnostics, on="protocol_id", validate="one_to_one")


def build_normalization_protocol_table(normalization: pd.DataFrame) -> pd.DataFrame:
    """Average eligible class rows within each endpoint pair, then weight pairs equally."""
    selected = normalization.loc[
        normalization["method"].eq("shap")
        & normalization["protocol_id"].isin(["S2_forward_time", "S3_rolling_window"])
    ].copy()
    keys = ["dataset_id", "normalization_id", "protocol_id", "model_name",
            "run_id_t1", "run_id_t2"]
    if selected.empty or selected[keys + ["class_id"]].isna().any().any():
        raise ValueError("Normalization rows require complete run-pair and class identity")
    if selected.duplicated(keys + ["class_id"]).any():
        raise ValueError("Duplicate normalization class rows within a run pair")
    if not np.isfinite(selected["edi"].to_numpy(dtype=float)).all():
        raise ValueError("Normalization EDI values must be finite")
    pairs = selected.groupby(keys, as_index=False).agg(mean_edi=("edi", "mean"))
    summary = pairs.groupby(
        ["dataset_id", "normalization_id", "protocol_id"], as_index=False
    ).agg(mean_edi=("mean_edi", "mean"))
    result = summary.pivot(
        index=["dataset_id", "normalization_id"], columns="protocol_id", values="mean_edi"
    ).reindex(columns=["S2_forward_time", "S3_rolling_window"]).reset_index()
    result["s3_minus_s2_mean_edi"] = result["S3_rolling_window"] - result["S2_forward_time"]
    return result.sort_values(["dataset_id", "normalization_id"])


def build(
    *,
    evidence_root: Path,
    monitor_root: Path,
    output_dir: Path,
) -> None:
    from src.stats.model_comparisons import (
        aggregate_configuration_pairs,
        paired_model_comparisons,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    source_hashes: dict[str, str] = {}
    output_hashes: dict[str, str] = {}

    def write_table(frame: pd.DataFrame, name: str) -> None:
        path = output_dir / name
        frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
        output_hashes[name] = _sha256(path)

    predictive_frames: list[pd.DataFrame] = []
    stability_frames: list[pd.DataFrame] = []
    normalization_frames: list[pd.DataFrame] = []
    sanity_frames: list[pd.DataFrame] = []

    for dataset_id, root_name in CORE_ROOTS.items():
        root = evidence_root / root_name
        for name, destination in (
            ("predictive_metrics.csv", predictive_frames),
            ("stability_metrics.csv", stability_frames),
            ("edi_normalization_sensitivity.csv", normalization_frames),
            ("sanity_checks.csv", sanity_frames),
        ):
            frame, path = _table(root, name)
            frame["dataset_id"] = dataset_id
            frame["source_root"] = root_name
            destination.append(frame)
            source_hashes[f"core/{root_name}/results/tables/{name}"] = _sha256(path)

    predictive = pd.concat(predictive_frames, ignore_index=True)
    stability = pd.concat(stability_frames, ignore_index=True)
    normalization = pd.concat(normalization_frames, ignore_index=True)
    sanity = pd.concat(sanity_frames, ignore_index=True)

    s1_predictive = (
        predictive.loc[predictive["protocol_id"].eq(S1)]
        .groupby(["dataset_id", "model_name"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            auroc_ovr_mean=("auroc_ovr", "mean"),
            n_classifier_runs=("run_id", "nunique"),
            n_s1_configs=("config_id", "nunique"),
        )
        .sort_values(["dataset_id", "model_name"])
    )
    write_table(s1_predictive, "predictive_s1.csv")

    temporal_predictive = (
        predictive.groupby(["dataset_id", "protocol_id", "model_name"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_classifier_runs=("run_id", "nunique"),
        )
        .sort_values(["dataset_id", "protocol_id", "model_name"])
    )
    write_table(temporal_predictive, "predictive_by_protocol_model.csv")

    shap = stability.loc[stability["method"].eq("shap")].copy()
    shap_protocol = (
        shap.groupby(["dataset_id", "protocol_id"], as_index=False)
        .agg(
            mean_edi=("edi", "mean"),
            std_edi=("edi", "std"),
            mean_spearman_rho=("spearman_rho", "mean"),
            mean_tko_at_10=("tko_at_10", "mean"),
            mean_sign_stability=("sign_stability", "mean"),
            n_class_rows=("edi", "size"),
            n_run_pairs=("run_id_t1", lambda x: shap.loc[x.index, ["run_id_t1", "run_id_t2"]].drop_duplicates().shape[0]),
        )
        .sort_values(["dataset_id", "protocol_id"])
    )
    write_table(shap_protocol, "shap_protocol_class_pooled.csv")

    shap_model_protocol = (
        shap.groupby(["dataset_id", "protocol_id", "model_name"], as_index=False)
        .agg(
            mean_edi=("edi", "mean"),
            mean_spearman_rho=("spearman_rho", "mean"),
            mean_tko_at_10=("tko_at_10", "mean"),
            mean_sign_stability=("sign_stability", "mean"),
            n_class_rows=("edi", "size"),
        )
        .sort_values(["dataset_id", "protocol_id", "mean_edi"])
    )
    write_table(shap_model_protocol, "shap_model_protocol_class_pooled.csv")

    scale_control = shap.copy()
    scale_control["rank_only"] = (
        (1 - scale_control["tko_at_10"])
        + (1 - scale_control["spearman_rho"]) / 2
    ) / 2
    scale_control["without_w1"] = (
        2 * scale_control["rank_only"] + (1 - scale_control["sign_stability"])
    ) / 3
    scale_summary = scale_control.groupby(
        ["dataset_id", "protocol_id", "model_name"], as_index=False
    ).agg(rank_only=("rank_only", "mean"), without_w1=("without_w1", "mean"),
          n_class_rows=("class_id", "size"))
    write_table(scale_summary, "model_scale_controls.csv")

    # Descriptive model means use every available correct-class SHAP row, with
    # classes averaged within run pairs and run pairs averaged within temporal
    # configuration pairs. Paired descriptive comparisons below additionally match
    # common classes separately for each model pair.
    model_configuration_frames: list[pd.DataFrame] = []
    for dataset_id, dataset_stability in shap.groupby("dataset_id", sort=True):
        configuration_values = aggregate_configuration_pairs(
            dataset_stability,
            metric_col="edi",
        )
        configuration_values["dataset_id"] = dataset_id
        model_configuration_frames.append(configuration_values)
    model_configuration_values = pd.concat(
        model_configuration_frames,
        ignore_index=True,
    )
    shap_model_configuration = (
        model_configuration_values.groupby(
            ["dataset_id", "model_name"], as_index=False
        )
        .agg(
            mean_edi=("metric_value", "mean"),
            n_configuration_pairs=("metric_value", "size"),
            n_run_pairs=("n_run_pairs", "sum"),
            n_measurement_rows=("n_measurement_rows", "sum"),
            min_classes_per_run_pair=("min_classes_per_run_pair", "min"),
            max_classes_per_run_pair=("max_classes_per_run_pair", "max"),
        )
        .sort_values(["dataset_id", "mean_edi"])
    )
    write_table(
        shap_model_configuration,
        "shap_model_configuration.csv",
    )

    stats_frames: list[pd.DataFrame] = []
    for dataset_id, dataset_stability in stability.groupby("dataset_id", sort=True):
        dataset_stats = paired_model_comparisons(
            dataset_stability,
            metric_col="edi",
        )
        dataset_stats["dataset_id"] = dataset_id
        dataset_stats["source_root"] = CORE_ROOTS[str(dataset_id)]
        stats_frames.append(dataset_stats)
    stats = pd.concat(stats_frames, ignore_index=True)
    stats_key = stats.loc[
        stats["method"].eq("shap")
        & stats["metric"].eq("edi")
        & (
            stats.apply(
                lambda row: {str(row["model_a"]), str(row["model_b"])}
                in (
                    {"random_forest", "logistic_regression"},
                    {"lightgbm", "xgboost"},
                ),
                axis=1,
            )
        )
    ].copy()
    write_table(
        stats_key.sort_values(["dataset_id", "model_a", "model_b"]),
        "statistical_key_pairs.csv",
    )

    write_table(build_normalization_protocol_table(normalization), "normalization_protocol.csv")

    sanity_summary = (
        sanity.groupby(["dataset_id", "randomization_type", "metric"], as_index=False)
        .agg(mean=("value", "mean"), std=("value", "std"), n=("value", "size"))
        .sort_values(["dataset_id", "metric", "randomization_type"])
    )
    write_table(sanity_summary, "sanity_summary.csv")


    rf_root = evidence_root / "rf_ablation_tls_ediq95"
    rf_edi, rf_edi_path = _table(rf_root, "rf_ablation_edi_contrasts.csv")
    rf_perf, rf_perf_path = _table(rf_root, "rf_ablation_performance_contrasts.csv")
    for path in (rf_edi_path, rf_perf_path):
        source_hashes[f"core/{path.relative_to(evidence_root).as_posix()}"] = _sha256(path)
    rf = rf_edi.merge(
        rf_perf,
        on=["baseline_model_id", "variant_model_id", "protocol_id"],
        how="left",
        validate="one_to_one",
        suffixes=("_edi", "_performance"),
    )
    for column in rf.columns:
        if "_ci_" in column:
            rf[column] = np.nan
    rf["evidence_consistent_with_baseline_advantage"] = False
    rf["reporting_status"] = "descriptive_only_shared_endpoint_and_period_dependence"
    write_table(rf.sort_values(["variant_model_id", "protocol_id"]), "rf_ablation_contrasts.csv")

    mlp_root = evidence_root / "mlp_ig_tls_ig256_ediq95"
    mlp_predictive, mlp_predictive_path = _table(mlp_root, "predictive_metrics.csv")
    mlp_stability, mlp_stability_path = _table(mlp_root, "stability_metrics.csv")
    mlp_roles, mlp_roles_path = _table(mlp_root, "ig_role_diagnostics.csv")
    for path in (mlp_predictive_path, mlp_stability_path, mlp_roles_path):
        source_hashes[f"core/{path.relative_to(evidence_root).as_posix()}"] = _sha256(path)
    mlp_protocol = build_mlp_protocol_table(mlp_predictive, mlp_stability, mlp_roles)
    write_table(mlp_protocol, "mlp_ig_protocol.csv")

    monitor_summary_path = monitor_root / "results" / "tables" / "monitor_budget_summary.csv"
    monitor_support_path = monitor_root / "results" / "tables" / "monitor_budget_effective_support.csv"
    monitor_summary = pd.read_csv(monitor_summary_path)
    monitor_support = pd.read_csv(monitor_support_path)
    for path in (monitor_summary_path, monitor_support_path):
        source_hashes[f"monitor/{path.relative_to(monitor_root).as_posix()}"] = _sha256(path)
    write_table(
        monitor_summary.loc[monitor_summary["percentile"].isin([60.0, 80.0, 95.0])]
        .sort_values(
            ["dataset_id", "percentile", "budget_per_class", "threshold_policy", "evaluation_scope"]
        ),
        "monitor_budget_key.csv",
    )
    support_aggregate = (
        monitor_support.groupby(["dataset_id", "budget_per_class"], as_index=False)
        .agg(
            n_class_window_pairs=("n_class_window_pairs", "sum"),
            fully_supported_pairs=("fully_supported_pairs", "sum"),
            minimum_effective_n=("effective_n_min", "min"),
            median_effective_n=("effective_n_median", "median"),
        )
    )
    support_aggregate["fully_supported_rate"] = (
        support_aggregate["fully_supported_pairs"]
        / support_aggregate["n_class_window_pairs"]
    )
    write_table(support_aggregate, "monitor_budget_support.csv")

    report: dict[str, Any] = {
        "status": "passed",
        "normalization_contrast_aggregation": [
            "average class rows within each endpoint pair",
            "average endpoint-pair values within each dataset, normalization and protocol",
            "S3 protocol mean minus S2 protocol mean",
        ],
        "source_hashes": source_hashes,
        "output_hashes": output_hashes,
        "output_files": len(output_hashes),
        "core_classifier_runs": int(predictive["run_id"].nunique()),
        "core_stability_rows": int(len(stability)),
        "model_comparison_inference": {
            "unit": "none_independence_not_established",
            "support_matching": "pairwise_common_class_within_seed_pair",
            "aggregation": [
                "align each model pair on common classes within each seed pair",
                "mean common-class values within each matched seed pair",
                "mean the three matched seed-pair values within each temporal configuration pair",
            ],
            "configuration_pairs": {
                str(dataset_id): int(count)
                for dataset_id, count in stats.groupby("dataset_id")[
                    "n_configuration_pairs"
                ].max().items()
            },
            "test": "not_performed_shared_endpoint_and_period_dependence",
            "effect": "paired rank-biserial correlation",
            "multiplicity": "not_applicable_no_p_values",
            "common_class_support": {
                str(dataset_id): {
                    f"{row.model_a}--{row.model_b}": {
                        "minimum_per_seed_pair": int(
                            row.min_common_classes_per_seed_pair
                        ),
                        "maximum_per_seed_pair": int(
                            row.max_common_classes_per_seed_pair
                        ),
                    }
                    for row in dataset_rows.itertuples(index=False)
                }
                for dataset_id, dataset_rows in stats.groupby(
                    "dataset_id", sort=True
                )
            },
        },
        "model_descriptive_summary": {
            "unit": "temporal_configuration_pair",
            "support": "all_available_correct_classes_per_model",
            "aggregation": [
                "average class rows within each endpoint pair",
                "average endpoint-pair values within each temporal configuration pair",
                "mean configuration-pair values within each dataset and model",
            ],
        },
    }
    (output_dir / "build_audit.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--monitor-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(
        evidence_root=args.evidence_root.resolve(),
        monitor_root=args.monitor_root.resolve(),
        output_dir=args.output_dir.resolve(),
    )


if __name__ == "__main__":
    main()
