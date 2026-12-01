from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.stats.reporting import DESCRIPTIVE_STATUS
from src.cli.run_ensemble_diagnostics import DIAGNOSTIC_METRICS
from src.common.config import read_yaml
from src.common.io import read_table, write_table


def _descriptive_mean(
    values: pd.DataFrame,
    *,
    value_col: str,
    cluster_col: str,
) -> tuple[float, float, float, int]:
    clean = values[[value_col, cluster_col]].dropna().copy()
    clusters = sorted(clean[cluster_col].astype(str).unique())
    point = float(clean[value_col].mean()) if not clean.empty else np.nan
    return point, np.nan, np.nan, len(clusters)


def build_rf_ablation_tables(
    predictive: pd.DataFrame,
    stability: pd.DataFrame,
    diagnostics: pd.DataFrame,
    *,
    baseline_model_id: str = "rf_baseline",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected = stability.copy()
    if "method" in selected.columns:
        selected = selected[selected["method"].astype(str) == "shap"].copy()
    selected = selected[selected["edi"].notna()].copy()

    stability_summary = (
        selected.groupby(["model_name", "protocol_id"], as_index=False)
        .agg(
            mean_edi=("edi", "mean"),
            median_edi=("edi", "median"),
            std_edi=("edi", "std"),
            n_edi_rows=("edi", "size"),
            n_stability_run_pairs=(
                "run_id_t1",
                lambda series: int(
                    selected.loc[series.index, ["run_id_t1", "run_id_t2"]]
                    .drop_duplicates()
                    .shape[0]
                ),
            ),
        )
    )
    performance_summary = (
        predictive.groupby(["model_name", "protocol_id"], as_index=False)
        .agg(
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            n_classifier_runs=("run_id", "nunique"),
        )
    )
    if diagnostics.empty:
        diagnostic_summary = pd.DataFrame(columns=["model_name", "protocol_id"])
    else:
        diagnostic_summary = diagnostics.groupby(
            ["model_name", "protocol_id"], as_index=False
        )[DIAGNOSTIC_METRICS].mean()
    summary = stability_summary.merge(
        performance_summary, on=["model_name", "protocol_id"], how="outer"
    ).merge(diagnostic_summary, on=["model_name", "protocol_id"], how="left")

    pair_keys = [
        "dataset_id",
        "protocol_id",
        "pair_type",
        "seed_pair",
        "class_id",
        "config_id_t1",
        "config_id_t2",
    ]
    baseline = selected[selected["model_name"].astype(str) == baseline_model_id][
        pair_keys + ["edi"]
    ].rename(columns={"edi": "edi_baseline"})
    contrast_rows: list[dict[str, Any]] = []
    variants = sorted(
        set(selected["model_name"].astype(str)).difference({baseline_model_id})
    )
    for variant in variants:
        candidate = selected[selected["model_name"].astype(str) == variant][
            pair_keys + ["edi"]
        ].rename(columns={"edi": "edi_variant"})
        merged = baseline.merge(candidate, on=pair_keys, how="inner", validate="one_to_one")
        merged["delta_edi_variant_minus_baseline"] = (
            merged["edi_variant"] - merged["edi_baseline"]
        )
        merged["cluster"] = (
            merged["protocol_id"].astype(str)
            + "::"
            + merged["pair_type"].astype(str)
            + "::"
            + merged["seed_pair"].astype(str)
            + "::"
            + merged["config_id_t1"].astype(str)
            + "::"
            + merged["config_id_t2"].astype(str)
        )
        for protocol_id, group in merged.groupby("protocol_id", sort=True):
            point, low, high, n_clusters = _descriptive_mean(
                group,
                value_col="delta_edi_variant_minus_baseline",
                cluster_col="cluster",
            )
            contrast_rows.append(
                {
                    "baseline_model_id": baseline_model_id,
                    "variant_model_id": variant,
                    "protocol_id": protocol_id,
                    "n_class_rows": int(len(group)),
                    "n_run_pair_clusters": n_clusters,
                    "mean_delta_edi_variant_minus_baseline": point,
                    "delta_edi_ci_low": low,
                    "delta_edi_ci_high": high,
                    "direction": "positive means variant is less stable",
                    "reporting_status": DESCRIPTIVE_STATUS,
                    "evidence_consistent_with_baseline_advantage": bool(
                        np.isfinite(low) and low > 0.0
                    ),
                }
            )
    edi_contrasts = pd.DataFrame(contrast_rows)

    performance_keys = ["dataset_id", "protocol_id", "config_id", "seed"]
    baseline_perf = predictive[
        predictive["model_name"].astype(str) == baseline_model_id
    ][performance_keys + ["macro_f1"]].rename(columns={"macro_f1": "macro_f1_baseline"})
    performance_rows: list[dict[str, Any]] = []
    for variant in variants:
        candidate_perf = predictive[
            predictive["model_name"].astype(str) == variant
        ][performance_keys + ["macro_f1"]].rename(columns={"macro_f1": "macro_f1_variant"})
        merged = baseline_perf.merge(
            candidate_perf,
            on=performance_keys,
            how="inner",
            validate="one_to_one",
        )
        merged["delta_macro_f1_variant_minus_baseline"] = (
            merged["macro_f1_variant"] - merged["macro_f1_baseline"]
        )
        merged["cluster"] = (
            merged["config_id"].astype(str) + "::" + merged["seed"].astype(str)
        )
        for protocol_id, group in merged.groupby("protocol_id", sort=True):
            point, low, high, n_clusters = _descriptive_mean(
                group,
                value_col="delta_macro_f1_variant_minus_baseline",
                cluster_col="cluster",
            )
            performance_rows.append(
                {
                    "baseline_model_id": baseline_model_id,
                    "variant_model_id": variant,
                    "protocol_id": protocol_id,
                    "reporting_status": DESCRIPTIVE_STATUS,
                    "n_classifier_pairs": int(len(group)),
                    "n_clusters": n_clusters,
                    "mean_delta_macro_f1_variant_minus_baseline": point,
                    "delta_macro_f1_ci_low": low,
                    "delta_macro_f1_ci_high": high,
                }
            )
    return summary, edi_contrasts, pd.DataFrame(performance_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze controlled Random Forest variants")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    experiment = read_yaml(args.config)
    output_root = Path(experiment["output_root"]).resolve()
    tables = output_root / "results" / "tables"
    predictive = read_table(tables / "predictive_metrics.csv")
    stability = read_table(tables / "stability_metrics.csv")
    diagnostics = read_table(tables / "ensemble_diagnostics.csv")
    rf_cfg = experiment.get("rf_ablation", {}) or {}
    summary, edi_contrasts, performance_contrasts = build_rf_ablation_tables(
        predictive,
        stability,
        diagnostics,
        baseline_model_id=str(rf_cfg.get("baseline_model_id", "rf_baseline")),
    )
    write_table(summary, tables / "rf_ablation_summary.csv")
    write_table(edi_contrasts, tables / "rf_ablation_edi_contrasts.csv")
    write_table(
        performance_contrasts,
        tables / "rf_ablation_performance_contrasts.csv",
    )
    print(f"Saved Random Forest ablation analyses under {tables}")


if __name__ == "__main__":
    main()
