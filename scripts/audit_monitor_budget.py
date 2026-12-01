#!/usr/bin/env python3
"""Independently audit the EDI Monitor attribution-budget analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


S1 = "S1_in_time"
BASELINE_PAIR_TYPE = "within_period_cross_seed"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _assert_close(actual: float, expected: float, label: str, *, atol: float = 1e-12) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=atol):
        raise AssertionError(f"{label}: actual={actual}, expected={expected}")


def _one(frame: pd.DataFrame, mask: pd.Series, label: str) -> pd.Series:
    selected = frame.loc[mask]
    if len(selected) != 1:
        raise AssertionError(f"{label}: expected one row, found {len(selected)}")
    return selected.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    root = Path(args.root).resolve()
    config = _read_yaml(config_path)
    tables = root / "results" / "tables"
    provenance = root / "provenance"
    required = {
        "stability": tables / "monitor_budget_stability.csv",
        "thresholds": tables / "monitor_budget_thresholds.csv",
        "exceedance": tables / "monitor_budget_exceedance.csv",
        "per_seed": tables / "monitor_budget_summary_per_seed.csv",
        "summary": tables / "monitor_budget_summary.csv",
        "support": tables / "monitor_budget_effective_support.csv",
        "primary_audit": provenance / "monitor_budget_audit.json",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing monitor-budget outputs: {missing}")

    stability = pd.read_csv(required["stability"])
    thresholds = pd.read_csv(required["thresholds"])
    exceedance = pd.read_csv(required["exceedance"])
    per_seed = pd.read_csv(required["per_seed"])
    summary = pd.read_csv(required["summary"])
    support = pd.read_csv(required["support"])
    primary_audit = json.loads(required["primary_audit"].read_text())
    if primary_audit.get("status") != "passed":
        raise AssertionError("Primary monitor-budget audit did not pass")

    expected_seeds = sorted(int(value) for value in config["subsample_seeds"])
    expected_percentiles = sorted(float(value) for value in config["percentiles"])
    expected_dataset_ids = sorted(str(item["dataset_id"]) for item in config["datasets"])
    if sorted(stability["dataset_id"].astype(str).unique()) != expected_dataset_ids:
        raise AssertionError("Dataset coverage differs from configuration")
    if sorted(stability["subsample_seed"].astype(int).unique()) != expected_seeds:
        raise AssertionError("Subsample-seed coverage differs from configuration")

    stability_key = [
        "dataset_id",
        "subsample_seed",
        "budget_per_class",
        "run_id_t1",
        "run_id_t2",
        "class_id",
    ]
    if stability.duplicated(stability_key).any():
        raise AssertionError("Duplicate monitor-budget stability rows")
    finite_columns = [
        "tko_at_5",
        "tko_at_10",
        "tko_at_20",
        "tko_at_30",
        "spearman_rho",
        "kendall_tau",
        "sign_stability",
        "w1_shift",
        "w1_ref95",
        "edi",
        "full_budget_reference_edi",
    ]
    if not np.isfinite(stability[finite_columns].to_numpy(dtype=float)).all():
        raise AssertionError("Monitor-budget stability output contains non-finite metrics")
    for column in ("tko_at_5", "tko_at_10", "tko_at_20", "tko_at_30", "sign_stability", "edi"):
        if not stability[column].between(0.0, 1.0).all():
            raise AssertionError(f"{column} is outside [0, 1]")
    for column in ("spearman_rho", "kendall_tau"):
        if not stability[column].between(-1.0, 1.0).all():
            raise AssertionError(f"{column} is outside [-1, 1]")
    threshold_group = ["dataset_id", "subsample_seed", "model_name", "budget_per_class"]
    for _, group in thresholds.groupby(threshold_group, dropna=False):
        ordered = group.sort_values("percentile")
        if (ordered["threshold"].diff().dropna() < -1e-12).any():
            raise AssertionError("Monitor thresholds are not monotone in percentile")
    exceedance_group = threshold_group + ["threshold_policy", "evaluation_scope"]
    for _, group in exceedance.groupby(exceedance_group, dropna=False):
        ordered = group.sort_values("percentile")
        if (ordered["exceedance_rate"].diff().dropna() > 1e-12).any():
            raise AssertionError("Exceedance rates are not non-increasing in percentile")

    max_full_edi_difference = 0.0
    max_threshold_difference = 0.0
    max_rate_difference = 0.0
    dataset_reports: dict[str, Any] = {}
    for dataset_cfg in config["datasets"]:
        dataset_id = str(dataset_cfg["dataset_id"])
        budgets = sorted(int(value) for value in dataset_cfg["budgets_per_class"])
        experiment_path = Path(dataset_cfg["experiment_config"]).resolve()
        stability_root = Path(dataset_cfg["stability_root"]).resolve()
        experiment = _read_yaml(experiment_path)
        monitor = experiment["monitor"]
        calibration_ids = [str(value) for value in monitor["calibration_config_ids"]]
        validation_ids = [str(value) for value in monitor["validation_config_ids"]]
        evaluation_ids = [str(value) for value in monitor["evaluation_config_ids"]]
        if int(experiment["explain"]["n_per_class"]) != max(budgets):
            raise AssertionError(f"Full budget mismatch for {dataset_id}")

        source_stability_path = stability_root / "results" / "tables" / "stability_metrics.csv"
        source_audit_path = stability_root / "provenance" / "edi_q95_recalibration_audit.json"
        source_threshold_path = stability_root / "results" / "tables" / "edi_monitor_thresholds.csv"
        source_benchmark_path = (
            stability_root / "results" / "tables" / "edi_monitor_benchmark_exceedance.csv"
        )
        recorded = primary_audit["datasets"][dataset_id]
        if _sha256(source_stability_path) != recorded["source_stability_sha256"]:
            raise AssertionError(f"Source stability hash changed for {dataset_id}")
        if _sha256(source_audit_path) != recorded["source_recalibration_audit_sha256"]:
            raise AssertionError(f"Source recalibration audit hash changed for {dataset_id}")
        if _sha256(experiment_path) != recorded["experiment_config_sha256"]:
            raise AssertionError(f"Experiment config hash changed for {dataset_id}")

        source_stability = pd.read_csv(source_stability_path)
        source_shap = source_stability.loc[source_stability["method"].eq("shap")].drop_duplicates(
            ["run_id_t1", "run_id_t2", "class_id"]
        )
        dataset_rows = stability.loc[stability["dataset_id"].eq(dataset_id)]
        expected_rows = len(source_shap) * len(budgets) * len(expected_seeds)
        if len(dataset_rows) != expected_rows:
            raise AssertionError(
                f"Stability Cartesian coverage mismatch for {dataset_id}: {len(dataset_rows)} != {expected_rows}"
            )
        if sorted(dataset_rows["budget_per_class"].astype(int).unique()) != budgets:
            raise AssertionError(f"Budget coverage mismatch for {dataset_id}")
        full_rows = dataset_rows.loc[dataset_rows["budget_per_class"].eq(max(budgets))]
        full_difference = float(
            np.max(np.abs(full_rows["edi"] - full_rows["full_budget_reference_edi"]))
        )
        if full_difference > 1e-8:
            raise AssertionError(f"Full-budget EDI mismatch for {dataset_id}: {full_difference}")
        max_full_edi_difference = max(max_full_edi_difference, full_difference)

        source_thresholds = pd.read_csv(source_threshold_path)
        source_benchmark = pd.read_csv(source_benchmark_path)
        for subsample_seed in expected_seeds:
            seed_rows = dataset_rows.loc[dataset_rows["subsample_seed"].eq(subsample_seed)]
            for model_name in sorted(seed_rows["model_name"].astype(str).unique()):
                model_rows = seed_rows.loc[seed_rows["model_name"].eq(model_name)]
                for budget in budgets:
                    budget_rows = model_rows.loc[model_rows["budget_per_class"].eq(budget)]
                    calibration = budget_rows.loc[
                        budget_rows["protocol_id"].eq(S1)
                        & budget_rows["pair_type"].eq(BASELINE_PAIR_TYPE)
                        & budget_rows["config_id_t1"].isin(calibration_ids)
                        & budget_rows["config_id_t2"].isin(calibration_ids)
                    ]
                    if calibration.empty:
                        raise AssertionError(f"Empty calibration: {dataset_id}/{model_name}/{budget}")
                    for percentile in expected_percentiles:
                        expected_threshold = float(np.percentile(calibration["edi"], percentile))
                        threshold_row = _one(
                            thresholds,
                            thresholds["dataset_id"].eq(dataset_id)
                            & thresholds["subsample_seed"].eq(subsample_seed)
                            & thresholds["model_name"].eq(model_name)
                            & thresholds["budget_per_class"].eq(budget)
                            & thresholds["percentile"].eq(percentile),
                            "threshold row",
                        )
                        _assert_close(threshold_row["threshold"], expected_threshold, "threshold")
                        if int(threshold_row["n_calibration"]) != len(calibration):
                            raise AssertionError("Calibration count mismatch")
                        max_threshold_difference = max(
                            max_threshold_difference,
                            abs(float(threshold_row["threshold"]) - expected_threshold),
                        )

                        full_threshold_row = _one(
                            thresholds,
                            thresholds["dataset_id"].eq(dataset_id)
                            & thresholds["subsample_seed"].eq(subsample_seed)
                            & thresholds["model_name"].eq(model_name)
                            & thresholds["budget_per_class"].eq(max(budgets))
                            & thresholds["percentile"].eq(percentile),
                            "full threshold row",
                        )
                        full_threshold = float(full_threshold_row["threshold"])
                        groups = {
                            "baseline_validation": budget_rows.loc[
                                budget_rows["protocol_id"].eq(S1)
                                & budget_rows["pair_type"].eq(BASELINE_PAIR_TYPE)
                                & budget_rows["config_id_t1"].isin(validation_ids)
                                & budget_rows["config_id_t2"].isin(validation_ids)
                            ],
                            "temporal_shift": budget_rows.loc[
                                ~budget_rows["protocol_id"].eq(S1)
                                & budget_rows["config_id_t1"].isin(evaluation_ids)
                                & budget_rows["config_id_t2"].isin(evaluation_ids)
                            ],
                        }
                        for policy, threshold_value in (
                            ("recalibrated_at_budget", expected_threshold),
                            ("fixed_full_budget", full_threshold),
                        ):
                            for scope, group in groups.items():
                                decisions = group["edi"].to_numpy(dtype=float) > threshold_value
                                full_decisions = (
                                    group["full_budget_reference_edi"].to_numpy(dtype=float)
                                    > full_threshold
                                )
                                detail = _one(
                                    exceedance,
                                    exceedance["dataset_id"].eq(dataset_id)
                                    & exceedance["subsample_seed"].eq(subsample_seed)
                                    & exceedance["model_name"].eq(model_name)
                                    & exceedance["budget_per_class"].eq(budget)
                                    & exceedance["percentile"].eq(percentile)
                                    & exceedance["threshold_policy"].eq(policy)
                                    & exceedance["evaluation_scope"].eq(scope),
                                    "exceedance row",
                                )
                                if int(detail["n_pairs"]) != len(group):
                                    raise AssertionError("Evaluation pair count mismatch")
                                if int(detail["n_exceedances"]) != int(decisions.sum()):
                                    raise AssertionError("Exceedance count mismatch")
                                expected_rate = float(decisions.mean())
                                expected_agreement = float(np.mean(decisions == full_decisions))
                                _assert_close(detail["exceedance_rate"], expected_rate, "exceedance rate")
                                _assert_close(
                                    detail["decision_agreement_with_full_budget"],
                                    expected_agreement,
                                    "decision agreement",
                                )
                                max_rate_difference = max(
                                    max_rate_difference,
                                    abs(float(detail["exceedance_rate"]) - expected_rate),
                                )

                source_threshold_model = source_thresholds.loc[
                    source_thresholds["model_name"].eq(model_name)
                ]
                for _, source_threshold in source_threshold_model.iterrows():
                    full_threshold_row = _one(
                        thresholds,
                        thresholds["dataset_id"].eq(dataset_id)
                        & thresholds["subsample_seed"].eq(subsample_seed)
                        & thresholds["model_name"].eq(model_name)
                        & thresholds["budget_per_class"].eq(max(budgets))
                        & thresholds["percentile"].eq(float(source_threshold["percentile"])),
                        "source full threshold row",
                    )
                    _assert_close(
                        full_threshold_row["threshold"],
                        source_threshold["threshold"],
                        "frozen full threshold",
                    )
                    source_benchmark_row = _one(
                        source_benchmark,
                        source_benchmark["model_name"].eq(model_name)
                        & source_benchmark["percentile"].eq(float(source_threshold["percentile"])),
                        "source benchmark row",
                    )
                    for scope, prefix in (
                        ("baseline_validation", "baseline_validation"),
                        ("temporal_shift", "temporal_shift"),
                    ):
                        detail = _one(
                            exceedance,
                            exceedance["dataset_id"].eq(dataset_id)
                            & exceedance["subsample_seed"].eq(subsample_seed)
                            & exceedance["model_name"].eq(model_name)
                            & exceedance["budget_per_class"].eq(max(budgets))
                            & exceedance["percentile"].eq(float(source_threshold["percentile"]))
                            & exceedance["threshold_policy"].eq("recalibrated_at_budget")
                            & exceedance["evaluation_scope"].eq(scope),
                            "source exceedance row",
                        )
                        if int(detail["n_pairs"]) != int(source_benchmark_row[f"n_{prefix}_pairs"]):
                            raise AssertionError("Frozen benchmark pair count mismatch")
                        if int(detail["n_exceedances"]) != int(
                            source_benchmark_row[f"n_{prefix}_exceedances"]
                        ):
                            raise AssertionError("Frozen benchmark exceedance count mismatch")

        dataset_reports[dataset_id] = {
            "source_shap_rows": int(len(source_shap)),
            "output_stability_rows": int(len(dataset_rows)),
            "full_budget_max_abs_edi_difference": full_difference,
        }

    support_key = ["dataset_id", "subsample_seed", "budget_per_class", "protocol_id"]
    for keys, group in stability.groupby(support_key, dropna=False):
        mask = pd.Series(True, index=support.index)
        for column, value in zip(support_key, keys):
            mask &= support[column].eq(value)
        row = _one(support, mask, "support row")
        if int(row["n_class_window_pairs"]) != len(group):
            raise AssertionError("Support row count mismatch")
        if int(row["fully_supported_pairs"]) != int(group["budget_fully_supported"].sum()):
            raise AssertionError("Fully-supported count mismatch")
        _assert_close(
            row["fully_supported_rate"],
            group["budget_fully_supported"].mean(),
            "fully-supported rate",
        )

    per_seed_key = [
        "dataset_id",
        "subsample_seed",
        "budget_per_class",
        "percentile",
        "threshold_policy",
        "evaluation_scope",
    ]
    for keys, group in exceedance.groupby(per_seed_key, dropna=False):
        mask = pd.Series(True, index=per_seed.index)
        for column, value in zip(per_seed_key, keys):
            mask &= per_seed[column].eq(value)
        row = _one(per_seed, mask, "per-seed summary row")
        n_pairs = int(group["n_pairs"].sum())
        n_exceedances = int(group["n_exceedances"].sum())
        if int(row["n_pairs"]) != n_pairs or int(row["n_exceedances"]) != n_exceedances:
            raise AssertionError("Per-seed summary count mismatch")
        _assert_close(row["exceedance_rate"], n_exceedances / n_pairs, "summary rate")
        expected_agreement = float(
            np.average(group["decision_agreement_with_full_budget"], weights=group["n_pairs"])
        )
        _assert_close(
            row["decision_agreement_with_full_budget"],
            expected_agreement,
            "summary agreement",
        )

    replicate_key = [
        "dataset_id",
        "budget_per_class",
        "percentile",
        "threshold_policy",
        "evaluation_scope",
    ]
    for keys, group in per_seed.groupby(replicate_key, dropna=False):
        mask = pd.Series(True, index=summary.index)
        for column, value in zip(replicate_key, keys):
            mask &= summary[column].eq(value)
        row = _one(summary, mask, "replicate summary row")
        if int(row["n_subsample_seeds"]) != len(expected_seeds):
            raise AssertionError("Replicate summary seed count mismatch")
        _assert_close(row["exceedance_rate_mean"], group["exceedance_rate"].mean(), "mean rate")
        _assert_close(row["exceedance_rate_min"], group["exceedance_rate"].min(), "minimum rate")
        _assert_close(row["exceedance_rate_max"], group["exceedance_rate"].max(), "maximum rate")
        _assert_close(
            row["decision_agreement_mean"],
            group["decision_agreement_with_full_budget"].mean(),
            "mean agreement",
        )
        _assert_close(
            row["decision_agreement_min"],
            group["decision_agreement_with_full_budget"].min(),
            "minimum agreement",
        )

    report = {
        "status": "passed",
        "config_sha256": _sha256(config_path),
        "datasets": dataset_reports,
        "row_counts": {
            "stability": int(len(stability)),
            "thresholds": int(len(thresholds)),
            "exceedance": int(len(exceedance)),
            "summary_per_seed": int(len(per_seed)),
            "summary": int(len(summary)),
            "support": int(len(support)),
        },
        "max_full_budget_edi_difference": max_full_edi_difference,
        "max_recomputed_threshold_difference": max_threshold_difference,
        "max_recomputed_exceedance_rate_difference": max_rate_difference,
        "interpretation_scope": (
            "Attribution-sample-budget sensitivity over class-window pairs; no incident labels, "
            "operational false-positive rates, or direct traffic-volume effects are inferred."
        ),
    }
    output_path = provenance / "independent_monitor_budget_audit.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
