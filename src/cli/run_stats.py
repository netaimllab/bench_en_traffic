from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common.config import ensure_dirs, read_yaml
from src.common.io import read_table, write_table
from src.stats.reporting import DESCRIPTIVE_STATUS
from src.stats.model_comparisons import paired_model_comparisons


def _empty_regression_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["term", "coef", "stderr", "pvalue", "metric", "n_obs", "model", "group_col", "formula", "status"]
    )


def _build_regression_input(
    *,
    output_root: Path,
    stability_df: pd.DataFrame,
    metric_col: str,
) -> pd.DataFrame:
    drift_path = output_root / "results" / "tables" / "feature_drift.csv"
    pred_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    if not drift_path.exists() or not pred_path.exists():
        return pd.DataFrame()

    drift_df = read_table(drift_path)
    pred_df = read_table(pred_path)
    if drift_df.empty or pred_df.empty:
        return pd.DataFrame()
    if "manifest" not in drift_df.columns or "manifest" not in pred_df.columns or "run_id" not in pred_df.columns:
        return pd.DataFrame()

    if "psi" not in drift_df.columns:
        return pd.DataFrame()
    drift_agg = (
        drift_df.groupby("manifest", dropna=False)["psi"]
        .mean()
        .reset_index()
        .rename(columns={"psi": "global_mean_psi"})
    )
    run_manifest = pred_df[["run_id", "manifest"]].dropna().drop_duplicates()

    reg = stability_df.copy()
    reg["metric_value"] = pd.to_numeric(reg[metric_col], errors="coerce")
    reg = reg.dropna(subset=["metric_value"]).copy()
    if reg.empty:
        return pd.DataFrame()

    if "pair_type" not in reg.columns:
        reg["pair_type"] = "unknown"
    if "protocol_id" not in reg.columns:
        reg["protocol_id"] = "unknown"

    reg["run_id_t1_base"] = reg["run_id_t1"].astype(str).str.replace(r"::(train|test)$", "", regex=True)
    reg["run_id_t2_base"] = reg["run_id_t2"].astype(str).str.replace(r"::(train|test)$", "", regex=True)

    reg = reg.merge(run_manifest.add_prefix("t2_"), left_on="run_id_t2_base", right_on="t2_run_id", how="left")
    reg = reg.merge(run_manifest.add_prefix("t1_"), left_on="run_id_t1_base", right_on="t1_run_id", how="left")
    reg["manifest_for_drift"] = reg["t2_manifest"].fillna(reg["t1_manifest"])
    reg = reg.merge(drift_agg, left_on="manifest_for_drift", right_on="manifest", how="left")
    reg["feature_drift"] = reg["global_mean_psi"]
    reg["feature_drift_source"] = "global_mean_psi"

    class_summary_path = output_root / "results" / "tables" / "class_feature_drift_summary.csv"
    if class_summary_path.exists() and "class_id" in reg.columns:
        class_summary = read_table(class_summary_path)
        required = {"manifest", "class_id", "mean_psi"}
        if not class_summary.empty and required.issubset(class_summary.columns):
            class_summary = class_summary[["manifest", "class_id", "mean_psi"]].copy()
            class_summary["class_key"] = class_summary["class_id"].astype(str)
            class_summary = class_summary.rename(columns={"mean_psi": "class_mean_psi"})
            reg["class_key"] = reg["class_id"].astype(str)
            reg = reg.merge(
                class_summary[["manifest", "class_key", "class_mean_psi"]],
                left_on=["manifest_for_drift", "class_key"],
                right_on=["manifest", "class_key"],
                how="left",
                suffixes=("", "_class"),
            )
            has_class_drift = reg["class_mean_psi"].notna()
            reg.loc[has_class_drift, "feature_drift"] = reg.loc[
                has_class_drift, "class_mean_psi"
            ]
            reg.loc[has_class_drift, "feature_drift_source"] = "class_mean_psi"
    reg = reg.dropna(subset=["feature_drift"]).copy()
    if reg.empty:
        return pd.DataFrame()

    gap_map = {"adjacent": 1.0, "train_vs_test": 1.0, "non_adjacent": 2.0}
    reg["time_gap"] = reg["pair_type"].map(gap_map).fillna(1.0)
    if "seed_pair" in reg.columns:
        reg["pair_group"] = reg["seed_pair"].astype(str)
    else:
        reg["pair_group"] = pd.to_numeric(reg["seed"], errors="coerce")
        reg = reg.dropna(subset=["pair_group"]).copy()
        reg["pair_group"] = reg["pair_group"].astype(int).astype(str)

    keep_cols = [
        "metric_value",
        "feature_drift",
        "feature_drift_source",
        "model_name",
        "protocol_id",
        "time_gap",
        "pair_group",
    ]
    if "method" in reg.columns:
        keep_cols.append("method")
    if "class_id" in reg.columns:
        keep_cols.append("class_id")
    return reg[keep_cols].dropna().reset_index(drop=True)


def _holm_with_nan(p_values: list[float]) -> list[float]:
    adjusted = [float("nan")] * len(p_values)
    finite_indices = [i for i, value in enumerate(p_values) if np.isfinite(value)]
    if not finite_indices:
        return adjusted
    finite_adjusted = holm_bonferroni([float(p_values[i]) for i in finite_indices])
    for index, value in zip(finite_indices, finite_adjusted):
        adjusted[index] = float(value)
    return adjusted


def _association_table(
    merged: pd.DataFrame,
    *,
    dimension: str,
    min_n: int = 20,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    columns = [
        "dataset_id",
        "model_name",
        "protocol_id",
        dimension,
        "n",
        "n_classes",
        "n_run_pairs",
        "mean_psi",
        "mean_edi",
        "spearman_rho",
        "rho_ci_low",
        "rho_ci_high",
        "n_bootstrap_valid",
        "status",
    ]
    rows: list[dict[str, Any]] = []
    group_cols = ["dataset_id", "model_name", "protocol_id", dimension]
    for keys, group in merged.groupby(group_cols, dropna=False, sort=True):
        values = group[
            ["mean_psi", "edi", "run_id_t1", "run_id_t2"]
        ].dropna()
        values["cluster_key"] = (
            values["run_id_t1"].astype(str) + "::" + values["run_id_t2"].astype(str)
        )
        n_clusters = int(values["cluster_key"].nunique())
        if (
            len(values) < min_n
            or n_clusters < 3
            or values["mean_psi"].nunique() < 2
            or values["edi"].nunique() < 2
        ):
            rho = float("nan")
            ci_low = float("nan")
            ci_high = float("nan")
            n_valid = 0
            status = "insufficient_clustered_support"
        else:
            rho = float(spearmanr(values["mean_psi"], values["edi"]).statistic)
            ci_low = ci_high = float("nan")
            n_valid = 0
            status = DESCRIPTIVE_STATUS
        rows.append(
            {
                "dataset_id": keys[0],
                "model_name": keys[1],
                "protocol_id": keys[2],
                dimension: keys[3],
                "n": int(len(values)),
                "n_classes": int(group["class_id"].nunique()),
                "n_run_pairs": n_clusters,
                "mean_psi": float(values["mean_psi"].mean()),
                "mean_edi": float(values["edi"].mean()),
                "spearman_rho": rho,
                "rho_ci_low": ci_low,
                "rho_ci_high": ci_high,
                "n_bootstrap_valid": int(n_valid),
                "status": status,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _build_class_drift_associations(
    *,
    output_root: Path,
    stability_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Relate class-conditional PSI to class-level EDI without causal claims."""
    drift_path = output_root / "results" / "tables" / "class_feature_drift.csv"
    pred_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    if not drift_path.exists() or not pred_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    drift = read_table(drift_path)
    predictive = read_table(pred_path)
    required_drift = {"manifest", "class_id", "feature", "feature_category", "psi"}
    required_stability = {
        "dataset_id",
        "protocol_id",
        "model_name",
        "class_id",
        "run_id_t1",
        "run_id_t2",
        "edi",
    }
    if (
        drift.empty
        or predictive.empty
        or not required_drift.issubset(drift.columns)
        or not required_stability.issubset(stability_df.columns)
    ):
        return pd.DataFrame(), pd.DataFrame()

    stability = stability_df.copy()
    if "method" in stability.columns:
        stability = stability[stability["method"].astype(str) == "shap"].copy()
    stability = stability[(stability["class_id"] != -1) & stability["edi"].notna()].copy()
    # The available PSI compares train/test within one fitted run. Other
    # protocols need new endpoint-specific PSI, not the later manifest's PSI.
    base_a = stability["run_id_t1"].astype(str).str.replace(r"::(train|test)$", "", regex=True)
    base_b = stability["run_id_t2"].astype(str).str.replace(r"::(train|test)$", "", regex=True)
    aligned = (stability["protocol_id"].eq("S2_forward_time")
               & stability["run_id_t1"].astype(str).str.endswith("::train")
               & stability["run_id_t2"].astype(str).str.endswith("::test")
               & base_a.eq(base_b))
    stability = stability.loc[aligned].copy()
    stability["run_id_t2_base"] = stability["run_id_t2"].astype(str).str.replace(
        r"::(train|test)$", "", regex=True
    )
    run_manifest = predictive[["run_id", "manifest"]].dropna().drop_duplicates("run_id")
    stability = stability.merge(
        run_manifest,
        left_on="run_id_t2_base",
        right_on="run_id",
        how="left",
    )
    stability["class_key"] = stability["class_id"].astype(str)
    drift["class_key"] = drift["class_id"].astype(str)

    base_keys = ["manifest", "class_key"]
    category_drift = (
        drift.groupby(base_keys + ["feature_category"], dropna=False)["psi"]
        .mean()
        .rename("mean_psi")
        .reset_index()
    )
    feature_drift = (
        drift.groupby(base_keys + ["feature"], dropna=False)["psi"]
        .mean()
        .rename("mean_psi")
        .reset_index()
    )

    stability_columns = [
        "dataset_id",
        "protocol_id",
        "model_name",
        "class_id",
        "class_key",
        "run_id_t1",
        "run_id_t2",
        "manifest",
        "edi",
    ]
    category_merged = stability[stability_columns].merge(
        category_drift,
        on=["manifest", "class_key"],
        how="inner",
    )
    feature_merged = stability[stability_columns].merge(
        feature_drift,
        on=["manifest", "class_key"],
        how="inner",
    )
    return (
        _association_table(category_merged, dimension="feature_category"),
        _association_table(feature_merged, dimension="feature"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical comparisons on stability metrics")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    parser.add_argument("--metric", default="edi_pi", help="Metric column for descriptive comparisons")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    output_root = Path(exp_cfg.get("output_root", ".")).resolve()

    stability_path = output_root / "results" / "tables" / "stability_metrics.csv"
    if not stability_path.exists():
        raise FileNotFoundError("stability_metrics.csv not found. Run run_metrics first.")

    df = read_table(stability_path)
    metric_col = args.metric
    if metric_col not in df.columns:
        raise ValueError(f"Metric '{metric_col}' not found in {stability_path}")

    if "method" not in df.columns:
        df["method"] = "unknown"
    if "protocol_id" not in df.columns:
        df["protocol_id"] = "unknown"
    if "config_id_t1" not in df.columns:
        df["config_id_t1"] = df["run_id_t1"].astype(str)
    if "config_id_t2" not in df.columns:
        df["config_id_t2"] = df["run_id_t2"].astype(str)
    if "seed_pair" not in df.columns:
        if {"seed_t1", "seed_t2"}.issubset(df.columns):
            df["seed_pair"] = df.apply(
                lambda row: "--".join(
                    sorted((str(row["seed_t1"]), str(row["seed_t2"])))
                ),
                axis=1,
            )
        elif "seed" in df.columns:
            df["seed_pair"] = df["seed"].astype(str)
        else:
            raise ValueError("Model comparisons require seed_pair or seed columns")
    if "class_id" not in df.columns:
        df["class_id"] = "__global__"
    method_names = sorted(df["method"].dropna().astype(str).unique().tolist())

    out_df = paired_model_comparisons(
        df,
        metric_col=metric_col,
    )
    if out_df.empty:
        out_df = pd.DataFrame(
            columns=[
                "model_a",
                "model_b",
                "method",
                "metric",
                "inference_unit",
                "support_matching",
                "n_pairs",
                "n_configuration_pairs",
                "n_run_pairs_a",
                "n_run_pairs_b",
                "n_matched_seed_pairs",
                "min_common_classes_per_seed_pair",
                "max_common_classes_per_seed_pair",
                "n_common_class_seed_rows",
                "permutation_mode",
                "perm_p",
                "wilcoxon_p",
                "paired_rank_biserial",
                "mean_a",
                "mean_b",
                "mean_difference_a_minus_b",
                "perm_p_holm",
                "wilcoxon_p_holm",
                "stat_note",
            ]
        )
    out_path = output_root / "results" / "tables" / "stat_tests.csv"
    ensure_dirs(out_path.parent)
    write_table(out_df, out_path)

    if out_df.empty:
        effect_df = pd.DataFrame(
            columns=[
                "method",
                "model_a",
                "model_b",
                "metric",
                "inference_unit",
                "support_matching",
                "n_configuration_pairs",
                "n_matched_seed_pairs",
                "min_common_classes_per_seed_pair",
                "max_common_classes_per_seed_pair",
                "mean_difference_a_minus_b",
                "paired_rank_biserial",
            ]
        )
    else:
        effect_df = out_df[
            [
                "method",
                "model_a",
                "model_b",
                "metric",
                "inference_unit",
                "support_matching",
                "n_configuration_pairs",
                "n_matched_seed_pairs",
                "min_common_classes_per_seed_pair",
                "max_common_classes_per_seed_pair",
                "mean_difference_a_minus_b",
                "paired_rank_biserial",
            ]
        ].copy()
    effect_path = output_root / "results" / "tables" / "effect_sizes.csv"
    write_table(effect_df, effect_path)

    # Preserve the legacy summary file, but withhold unvalidated intervals.
    bootstrap_rows = []
    boot_metric_cols = [c for c in [metric_col, "tko_at_10", "spearman_rho", "sign_stability", "w1_shift"] if c in df.columns]
    for method_name in method_names:
        method_df = df[df["method"].astype(str) == method_name].copy()
        method_model_names = sorted(method_df["model_name"].dropna().astype(str).unique().tolist())
        for model_name in method_model_names:
            mdf = method_df[method_df["model_name"] == model_name]
            for mc in boot_metric_cols:
                tmp = mdf[[mc]].dropna().copy()
                if len(tmp) >= 3:
                    tmp = tmp.rename(columns={mc: "value"})
                    ci = {"mean": float(tmp["value"].mean()), "ci_low": np.nan, "ci_high": np.nan}
                    bootstrap_rows.append({
                        "method": method_name,
                        "model_name": model_name,
                        "metric": mc,
                        "mean": ci["mean"],
                        "ci_lo": ci["ci_low"],
                        "ci_hi": ci["ci_high"],
                        "n": int(len(tmp)),
                        "n_bootstrap": 0,
                        "status": DESCRIPTIVE_STATUS,
                    })
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_path = output_root / "results" / "tables" / "bootstrap_ci.csv"
    ensure_dirs(bootstrap_path.parent)
    write_table(bootstrap_df, bootstrap_path)

    reg_path = output_root / "results" / "tables" / "regression_rq4.csv"
    # No model of the shared-period dependence has been validated.
    regression_out = _empty_regression_df()
    regression_out.loc[0] = {"status": DESCRIPTIVE_STATUS, "metric": metric_col, "n_obs": len(df)}
    write_table(regression_out, reg_path)

    category_assoc, feature_assoc = _build_class_drift_associations(
        output_root=output_root,
        stability_df=df,
    )
    write_table(
        category_assoc,
        output_root / "results" / "tables" / "feature_category_edi_association.csv",
    )
    write_table(
        feature_assoc,
        output_root / "results" / "tables" / "class_feature_edi_association.csv",
    )
    print(f"Saved descriptive comparisons (no inferential tests) to {out_path}")


if __name__ == "__main__":
    main()
