from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import ensure_dirs, read_yaml
from src.common.io import read_table, write_table
from src.metrics.stability import (
    attribution_shift,
    compute_edi,
    rank_correlation,
    sign_stability,
    tko_at_k,
)


S1 = "S1_in_time"


@dataclass
class BudgetArtifact:
    key: str
    local: np.ndarray
    meta: pd.DataFrame
    feature_names: list[str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_order(sample_ids: np.ndarray, *, key: str, seed: int) -> np.ndarray:
    tokens = [
        hashlib.sha256(f"{seed}|{key}|{sample_id}".encode("utf-8")).digest()
        for sample_id in sample_ids
    ]
    return np.argsort(np.asarray(tokens, dtype="S32"), kind="stable")


def _nested_positions(
    meta: pd.DataFrame,
    *,
    class_id: int,
    budgets: list[int],
    artifact_key: str,
    seed: int,
) -> dict[int, np.ndarray]:
    labels = meta["label"].to_numpy(dtype=int)
    predictions = meta["y_pred"].to_numpy(dtype=int)
    # Production class-level SHAP aggregates are computed on correctly
    # classified samples only. Match that population before varying its budget.
    class_positions = np.flatnonzero(
        (labels == int(class_id)) & (predictions == labels)
    )
    if class_positions.size == 0:
        return {}
    sample_ids = meta.iloc[class_positions]["sample_id"].astype(str).to_numpy()
    order = _stable_order(sample_ids, key=f"{artifact_key}|class={class_id}", seed=seed)
    shuffled = class_positions[order]
    result: dict[int, np.ndarray] = {}
    for budget in sorted(set(int(value) for value in budgets)):
        if budget <= 0:
            raise ValueError("Monitor sample budgets must be positive")
        if budget >= class_positions.size:
            result[budget] = class_positions
        else:
            result[budget] = np.sort(shuffled[:budget])
    return result


def _safe_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    rho, tau = rank_correlation(a, b)
    return (0.0 if not np.isfinite(rho) else float(rho), 0.0 if not np.isfinite(tau) else float(tau))


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    p = successes / total
    denominator = 1.0 + z**2 / total
    center = (p + z**2 / (2.0 * total)) / denominator
    radius = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * total)) / total) / denominator
    return float(center - radius), float(center + radius)


def _parse_role(run_id: str) -> tuple[str, str]:
    if run_id.endswith("::train"):
        return run_id[: -len("::train")], "_train"
    if run_id.endswith("::test"):
        return run_id[: -len("::test")], ""
    return run_id, ""


def _load_artifact(source_root: Path, run_id: str) -> BudgetArtifact:
    base_run_id, suffix = _parse_role(run_id)
    run_dir = source_root / "results" / "checkpoints" / "explanations" / base_run_id
    local_path = run_dir / f"local_shap{suffix}.npy"
    meta_path = run_dir / f"local_shap_meta{suffix}.csv"
    global_path = run_dir / f"global_shap_abs{suffix}.csv"
    for path in (local_path, meta_path, global_path):
        if not path.exists():
            raise FileNotFoundError(path)
    local = np.load(local_path, mmap_mode="r")
    meta = read_table(meta_path)
    required_meta = {"sample_id", "label", "y_pred"}
    if not required_meta.issubset(meta.columns):
        raise ValueError(f"Missing metadata columns at {meta_path}")
    if local.ndim != 2 or local.shape[0] != len(meta):
        raise ValueError(f"SHAP/metadata shape mismatch for {run_id}")
    global_abs = read_table(global_path)
    feature_names = [column for column in global_abs.columns if column not in {"class_id", "n_samples"}]
    if len(feature_names) != local.shape[1]:
        raise ValueError(f"Feature-count mismatch for {run_id}")
    return BudgetArtifact(key=run_id, local=local, meta=meta, feature_names=feature_names)


def _pair_budget_row(
    row: pd.Series,
    artifact_a: BudgetArtifact,
    artifact_b: BudgetArtifact,
    *,
    budget: int,
    all_budgets: list[int],
    seed: int,
    w1_ref95: float,
    sign_eps: float,
) -> dict[str, Any] | None:
    class_id = int(row["class_id"])
    positions_a = _nested_positions(
        artifact_a.meta,
        class_id=class_id,
        budgets=all_budgets,
        artifact_key=artifact_a.key,
        seed=seed,
    ).get(budget)
    positions_b = _nested_positions(
        artifact_b.meta,
        class_id=class_id,
        budgets=all_budgets,
        artifact_key=artifact_b.key,
        seed=seed,
    ).get(budget)
    if positions_a is None or positions_b is None or not len(positions_a) or not len(positions_b):
        return None
    if artifact_a.feature_names != artifact_b.feature_names:
        raise ValueError(f"Feature order differs for {artifact_a.key} and {artifact_b.key}")

    local_a = np.asarray(artifact_a.local[positions_a], dtype=float)
    local_b = np.asarray(artifact_b.local[positions_b], dtype=float)
    abs_a = np.mean(np.abs(local_a), axis=0)
    abs_b = np.mean(np.abs(local_b), axis=0)
    signed_a = np.mean(local_a, axis=0)
    signed_b = np.mean(local_b, axis=0)
    features = artifact_a.feature_names
    rank_a = [features[index] for index in np.argsort(-abs_a)]
    rank_b = [features[index] for index in np.argsort(-abs_b)]
    rho, tau = _safe_corr(abs_a, abs_b)
    tko5 = tko_at_k(rank_a, rank_b, k=5)
    tko10 = tko_at_k(rank_a, rank_b, k=10)
    tko20 = tko_at_k(rank_a, rank_b, k=20)
    tko30 = tko_at_k(rank_a, rank_b, k=30)
    signs = sign_stability(signed_a, signed_b, eps=sign_eps)
    w1 = attribution_shift(local_a, local_b)
    edi = compute_edi(
        tko=tko10,
        rho=rho,
        sign_stab=signs,
        w1_shift=w1,
        w1_ref95=w1_ref95,
    )
    return {
        "dataset_id": str(row["dataset_id"]),
        "subsample_seed": int(seed),
        "budget_per_class": int(budget),
        "protocol_id": str(row["protocol_id"]),
        "pair_type": str(row["pair_type"]),
        "model_name": str(row["model_name"]),
        "class_id": class_id,
        "config_id_t1": str(row["config_id_t1"]),
        "config_id_t2": str(row["config_id_t2"]),
        "run_id_t1": str(row["run_id_t1"]),
        "run_id_t2": str(row["run_id_t2"]),
        "n_class_t1": int(len(positions_a)),
        "n_class_t2": int(len(positions_b)),
        "effective_n_min": int(min(len(positions_a), len(positions_b))),
        "budget_fully_supported": bool(
            len(positions_a) >= int(budget) and len(positions_b) >= int(budget)
        ),
        "tko_at_5": float(tko5),
        "tko_at_10": float(tko10),
        "tko_at_20": float(tko20),
        "tko_at_30": float(tko30),
        "spearman_rho": rho,
        "kendall_tau": tau,
        "sign_stability": float(signs),
        "w1_shift": float(w1),
        "w1_ref95": float(w1_ref95),
        "edi": float(edi),
        "full_budget_reference_edi": float(row["edi"]),
    }


def _monitor_outputs(
    stability: pd.DataFrame,
    thresholds_source: pd.DataFrame,
    *,
    budgets: list[int],
    percentiles: list[float],
    validation_config_ids: list[str],
    evaluation_config_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subsample_seeds = stability["subsample_seed"].drop_duplicates().tolist()
    if len(subsample_seeds) != 1:
        raise ValueError("Monitor outputs must be computed for one subsample seed at a time")
    subsample_seed = int(subsample_seeds[0])
    max_budget = max(budgets)
    calibration_ids = (
        thresholds_source.groupby("model_name")["calibration_config_ids"].first().astype(str).to_dict()
    )
    threshold_rows: list[dict[str, Any]] = []
    full_thresholds: dict[tuple[str, float], float] = {}
    for model_name, calibration_id in calibration_ids.items():
        calibration = stability.loc[
            stability["model_name"].eq(model_name)
            & stability["protocol_id"].eq(S1)
            & stability["config_id_t1"].eq(calibration_id)
            & stability["config_id_t2"].eq(calibration_id)
        ]
        for budget in budgets:
            values = calibration.loc[calibration["budget_per_class"].eq(budget), "edi"].to_numpy(dtype=float)
            if values.size == 0:
                raise ValueError(f"No calibration rows for {model_name} at budget {budget}")
            for percentile in percentiles:
                threshold = float(np.percentile(values, percentile))
                threshold_rows.append(
                    {
                        "dataset_id": str(stability["dataset_id"].iloc[0]),
                        "subsample_seed": subsample_seed,
                        "model_name": model_name,
                        "budget_per_class": budget,
                        "percentile": percentile,
                        "threshold": threshold,
                        "n_calibration": int(values.size),
                        "calibration_config_id": calibration_id,
                    }
                )
                if budget == max_budget:
                    full_thresholds[model_name, percentile] = threshold
    thresholds = pd.DataFrame(threshold_rows)

    exceedance_rows: list[dict[str, Any]] = []
    for _, threshold_row in thresholds.iterrows():
        model_name = str(threshold_row["model_name"])
        budget = int(threshold_row["budget_per_class"])
        percentile = float(threshold_row["percentile"])
        calibration_id = str(threshold_row["calibration_config_id"])
        budget_rows = stability.loc[
            stability["model_name"].eq(model_name)
            & stability["budget_per_class"].eq(budget)
        ].copy()
        groups = {
            "baseline_validation": budget_rows.loc[
                budget_rows["protocol_id"].eq(S1)
                & budget_rows["pair_type"].eq("within_period_cross_seed")
                & budget_rows["config_id_t1"].isin(validation_config_ids)
                & budget_rows["config_id_t2"].isin(validation_config_ids)
            ],
            "temporal_shift": budget_rows.loc[
                ~budget_rows["protocol_id"].eq(S1)
                & budget_rows["config_id_t1"].isin(evaluation_config_ids)
                & budget_rows["config_id_t2"].isin(evaluation_config_ids)
            ],
        }
        for policy, threshold in (
            ("recalibrated_at_budget", float(threshold_row["threshold"])),
            ("fixed_full_budget", float(full_thresholds[model_name, percentile])),
        ):
            for evaluation_scope, group in groups.items():
                values = group["edi"].to_numpy(dtype=float)
                full_values = group["full_budget_reference_edi"].to_numpy(dtype=float)
                exceed = values > threshold
                full_exceed = full_values > full_thresholds[model_name, percentile]
                n = int(values.size)
                x = int(exceed.sum())
                low, high = _wilson_interval(x, n)
                exceedance_rows.append(
                    {
                        "dataset_id": str(stability["dataset_id"].iloc[0]),
                        "subsample_seed": subsample_seed,
                        "model_name": model_name,
                        "budget_per_class": budget,
                        "percentile": percentile,
                        "threshold_policy": policy,
                        "threshold": threshold,
                        "evaluation_scope": evaluation_scope,
                        "n_pairs": n,
                        "n_exceedances": x,
                        "exceedance_rate": x / n if n else float("nan"),
                        "ci_low": low,
                        "ci_high": high,
                        "decision_agreement_with_full_budget": float(np.mean(exceed == full_exceed)) if n else float("nan"),
                    }
                )
    return thresholds, pd.DataFrame(exceedance_rows)


def _validate_full_budget_monitor(
    *,
    thresholds: pd.DataFrame,
    exceedance: pd.DataFrame,
    threshold_source: pd.DataFrame,
    benchmark_source: pd.DataFrame,
    max_budget: int,
) -> dict[str, float | int]:
    full_thresholds = thresholds.loc[thresholds["budget_per_class"].eq(max_budget)].copy()
    threshold_join = full_thresholds.merge(
        threshold_source[["model_name", "percentile", "threshold", "n_calibration"]],
        on=["model_name", "percentile"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_source"),
    )
    if threshold_join["threshold_source"].isna().any():
        raise ValueError("Full-budget monitor threshold source join is incomplete")
    threshold_difference = float(
        np.max(np.abs(threshold_join["threshold"] - threshold_join["threshold_source"]))
    )
    calibration_count_difference = int(
        np.max(
            np.abs(
                threshold_join["n_calibration"].astype(int)
                - threshold_join["n_calibration_source"].astype(int)
            )
        )
    )

    full_exceedance = exceedance.loc[
        exceedance["budget_per_class"].eq(max_budget)
        & exceedance["threshold_policy"].eq("recalibrated_at_budget")
    ].copy()
    benchmark_columns = ["model_name", "percentile"]
    source_long_rows: list[dict[str, Any]] = []
    for _, row in benchmark_source.iterrows():
        for scope, prefix in (
            ("baseline_validation", "baseline_validation"),
            ("temporal_shift", "temporal_shift"),
        ):
            source_long_rows.append(
                {
                    "model_name": str(row["model_name"]),
                    "percentile": float(row["percentile"]),
                    "evaluation_scope": scope,
                    "n_pairs_source": int(row[f"n_{prefix}_pairs"]),
                    "n_exceedances_source": int(row[f"n_{prefix}_exceedances"]),
                    "exceedance_rate_source": float(row[f"{prefix}_exceedance_rate"]),
                }
            )
    source_long = pd.DataFrame(source_long_rows)
    joined = full_exceedance.merge(
        source_long,
        on=benchmark_columns + ["evaluation_scope"],
        how="left",
        validate="many_to_one",
    )
    if joined["n_pairs_source"].isna().any():
        raise ValueError("Full-budget monitor benchmark source join is incomplete")
    pair_count_difference = int(
        np.max(np.abs(joined["n_pairs"].astype(int) - joined["n_pairs_source"].astype(int)))
    )
    exceedance_count_difference = int(
        np.max(
            np.abs(
                joined["n_exceedances"].astype(int)
                - joined["n_exceedances_source"].astype(int)
            )
        )
    )
    rate_difference = float(
        np.max(np.abs(joined["exceedance_rate"] - joined["exceedance_rate_source"]))
    )
    if (
        threshold_difference > 1e-12
        or calibration_count_difference != 0
        or pair_count_difference != 0
        or exceedance_count_difference != 0
        or rate_difference > 1e-12
    ):
        raise ValueError(
            "Full-budget monitor reproduction failed: "
            f"threshold_diff={threshold_difference}, calibration_n_diff={calibration_count_difference}, "
            f"pair_n_diff={pair_count_difference}, exceedance_n_diff={exceedance_count_difference}, "
            f"rate_diff={rate_difference}"
        )
    return {
        "threshold_max_abs_difference": threshold_difference,
        "calibration_count_max_abs_difference": calibration_count_difference,
        "pair_count_max_abs_difference": pair_count_difference,
        "exceedance_count_max_abs_difference": exceedance_count_difference,
        "exceedance_rate_max_abs_difference": rate_difference,
    }


def _aggregate_exceedance(exceedance: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = [
        "dataset_id",
        "subsample_seed",
        "budget_per_class",
        "percentile",
        "threshold_policy",
        "evaluation_scope",
    ]
    for keys, group in exceedance.groupby(group_columns, dropna=False):
        n = int(group["n_pairs"].sum())
        x = int(group["n_exceedances"].sum())
        low, high = _wilson_interval(x, n)
        agreement = float(
            np.average(group["decision_agreement_with_full_budget"], weights=group["n_pairs"])
        )
        rows.append(
            dict(
                zip(group_columns, keys),
                n_models=int(group["model_name"].nunique()),
                n_pairs=n,
                n_exceedances=x,
                exceedance_rate=x / n if n else float("nan"),
                ci_low=low,
                ci_high=high,
                decision_agreement_with_full_budget=agreement,
            )
        )
    return pd.DataFrame(rows).sort_values(group_columns)


def _aggregate_replicates(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = [
        "dataset_id",
        "budget_per_class",
        "percentile",
        "threshold_policy",
        "evaluation_scope",
    ]
    for keys, group in per_seed.groupby(group_columns, dropna=False):
        rows.append(
            dict(
                zip(group_columns, keys),
                n_subsample_seeds=int(group["subsample_seed"].nunique()),
                n_models=int(group["n_models"].max()),
                n_pairs_per_seed_min=int(group["n_pairs"].min()),
                n_pairs_per_seed_max=int(group["n_pairs"].max()),
                exceedance_rate_mean=float(group["exceedance_rate"].mean()),
                exceedance_rate_min=float(group["exceedance_rate"].min()),
                exceedance_rate_max=float(group["exceedance_rate"].max()),
                decision_agreement_mean=float(
                    group["decision_agreement_with_full_budget"].mean()
                ),
                decision_agreement_min=float(
                    group["decision_agreement_with_full_budget"].min()
                ),
            )
        )
    return pd.DataFrame(rows).sort_values(group_columns)


def _aggregate_support(stability: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["dataset_id", "subsample_seed", "budget_per_class", "protocol_id"]
    for keys, group in stability.groupby(group_columns, dropna=False):
        rows.append(
            dict(
                zip(group_columns, keys),
                n_class_window_pairs=int(len(group)),
                fully_supported_pairs=int(group["budget_fully_supported"].sum()),
                fully_supported_rate=float(group["budget_fully_supported"].mean()),
                effective_n_min=int(group["effective_n_min"].min()),
                effective_n_median=float(group["effective_n_min"].median()),
            )
        )
    return pd.DataFrame(rows).sort_values(group_columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze EDI Monitor sample-budget sensitivity")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = read_yaml(config_path)
    output_root = Path(config["output_root"]).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output root must be new and empty: {output_root}")
    tables = output_root / "results" / "tables"
    provenance = output_root / "provenance"
    ensure_dirs(tables, provenance)

    subsample_seeds = [
        int(value)
        for value in config.get("subsample_seeds", [config.get("seed", 2026)])
    ]
    if len(set(subsample_seeds)) != len(subsample_seeds):
        raise ValueError("subsample_seeds must be unique")
    sign_eps = float(config.get("sign_eps", 1e-6))
    percentiles = [float(value) for value in config.get("percentiles", [60, 70, 80, 90, 95])]
    all_budget_rows: list[pd.DataFrame] = []
    all_thresholds: list[pd.DataFrame] = []
    all_exceedance: list[pd.DataFrame] = []
    audit_datasets: dict[str, Any] = {}

    for dataset_cfg in config.get("datasets", []):
        dataset_id = str(dataset_cfg["dataset_id"])
        source_root = Path(dataset_cfg["source_root"]).resolve()
        stability_root = Path(dataset_cfg["stability_root"]).resolve()
        experiment_config_path = Path(dataset_cfg["experiment_config"]).resolve()
        experiment_config = read_yaml(experiment_config_path)
        monitor_config = experiment_config.get("monitor", {})
        validation_config_ids = [
            str(value) for value in monitor_config.get("validation_config_ids", [])
        ]
        evaluation_config_ids = [
            str(value) for value in monitor_config.get("evaluation_config_ids", [])
        ]
        budgets = sorted(set(int(value) for value in dataset_cfg["budgets_per_class"]))
        if len(budgets) < 2:
            raise ValueError(f"At least two budgets are required for {dataset_id}")
        if int(experiment_config.get("explain", {}).get("n_per_class", 0)) != max(budgets):
            raise ValueError(f"Largest budget does not match frozen SHAP budget for {dataset_id}")
        if not bool(experiment_config.get("explain", {}).get("correct_only_global", False)):
            raise ValueError(f"Budget analysis requires correct-only global SHAP for {dataset_id}")
        if not validation_config_ids or not evaluation_config_ids:
            raise ValueError(f"Monitor partitions are incomplete for {dataset_id}")
        stability_path = stability_root / "results" / "tables" / "stability_metrics.csv"
        audit_path = stability_root / "provenance" / "edi_q95_recalibration_audit.json"
        stability = read_table(stability_path)
        stability = stability.loc[stability["method"].eq("shap")].copy()
        audit = json.loads(audit_path.read_text())
        if audit.get("status") != "passed" or audit.get("primary_q95_max_abs_edi_difference") != 0.0:
            raise ValueError(f"Ineligible v3 root for {dataset_id}")
        w1_ref95 = float(next(iter(audit["frozen_scales"].values())))

        unique_rows = stability.drop_duplicates(
            ["run_id_t1", "run_id_t2", "class_id"]
        ).reset_index(drop=True)

        @lru_cache(maxsize=None)
        def artifact(run_id: str) -> BudgetArtifact:
            return _load_artifact(source_root, run_id)

        threshold_source = read_table(
            stability_root / "results" / "tables" / "edi_monitor_thresholds.csv"
        )
        benchmark_source = read_table(
            stability_root
            / "results"
            / "tables"
            / "edi_monitor_benchmark_exceedance.csv"
        )
        max_differences: dict[str, float] = {}
        monitor_reproduction: dict[str, dict[str, float | int]] = {}
        for subsample_seed in subsample_seeds:
            budget_rows: list[dict[str, Any]] = []
            for _, row in unique_rows.iterrows():
                artifact_a = artifact(str(row["run_id_t1"]))
                artifact_b = artifact(str(row["run_id_t2"]))
                for budget in budgets:
                    result = _pair_budget_row(
                        row,
                        artifact_a,
                        artifact_b,
                        budget=budget,
                        all_budgets=budgets,
                        seed=subsample_seed,
                        w1_ref95=w1_ref95,
                        sign_eps=sign_eps,
                    )
                    if result is not None:
                        budget_rows.append(result)
            budget_frame = pd.DataFrame(budget_rows)
            max_budget_rows = budget_frame.loc[
                budget_frame["budget_per_class"].eq(max(budgets))
            ]
            max_difference = float(
                np.max(
                    np.abs(
                        max_budget_rows["edi"]
                        - max_budget_rows["full_budget_reference_edi"]
                    )
                )
            )
            if len(max_budget_rows) != len(unique_rows) or max_difference > 1e-8:
                raise ValueError(
                    f"Full-budget reproduction failed for {dataset_id}, seed={subsample_seed}: "
                    f"rows={len(max_budget_rows)}/{len(unique_rows)}, max_diff={max_difference}"
                )
            thresholds, exceedance = _monitor_outputs(
                budget_frame,
                threshold_source,
                budgets=budgets,
                percentiles=percentiles,
                validation_config_ids=validation_config_ids,
                evaluation_config_ids=evaluation_config_ids,
            )
            monitor_reproduction[str(subsample_seed)] = _validate_full_budget_monitor(
                thresholds=thresholds,
                exceedance=exceedance,
                threshold_source=threshold_source,
                benchmark_source=benchmark_source,
                max_budget=max(budgets),
            )
            all_budget_rows.append(budget_frame)
            all_thresholds.append(thresholds)
            all_exceedance.append(exceedance)
            max_differences[str(subsample_seed)] = max_difference
        audit_datasets[dataset_id] = {
            "source_root": str(source_root),
            "stability_root": str(stability_root),
            "budgets_per_class": budgets,
            "subsample_seeds": subsample_seeds,
            "experiment_config": str(experiment_config_path),
            "experiment_config_sha256": _sha256(experiment_config_path),
            "validation_config_ids": validation_config_ids,
            "evaluation_config_ids": evaluation_config_ids,
            "source_stability_sha256": _sha256(stability_path),
            "source_recalibration_audit_sha256": _sha256(audit_path),
            "source_shap_rows": int(len(unique_rows)),
            "full_budget_rows_per_seed": int(len(unique_rows)),
            "full_budget_max_abs_edi_difference_by_seed": max_differences,
            "full_budget_monitor_reproduction_by_seed": monitor_reproduction,
        }

    budget_output = pd.concat(all_budget_rows, ignore_index=True)
    threshold_output = pd.concat(all_thresholds, ignore_index=True)
    exceedance_output = pd.concat(all_exceedance, ignore_index=True)
    per_seed_summary = _aggregate_exceedance(exceedance_output)
    summary_output = _aggregate_replicates(per_seed_summary)
    support_output = _aggregate_support(budget_output)
    write_table(budget_output, tables / "monitor_budget_stability.csv")
    write_table(threshold_output, tables / "monitor_budget_thresholds.csv")
    write_table(exceedance_output, tables / "monitor_budget_exceedance.csv")
    write_table(per_seed_summary, tables / "monitor_budget_summary_per_seed.csv")
    write_table(summary_output, tables / "monitor_budget_summary.csv")
    write_table(support_output, tables / "monitor_budget_effective_support.csv")

    report = {
        "status": "passed",
        "subsample_seeds": subsample_seeds,
        "percentiles": percentiles,
        "datasets": audit_datasets,
        "output_rows": {
            "monitor_budget_stability": int(len(budget_output)),
            "monitor_budget_thresholds": int(len(threshold_output)),
            "monitor_budget_exceedance": int(len(exceedance_output)),
            "monitor_budget_summary_per_seed": int(len(per_seed_summary)),
            "monitor_budget_summary": int(len(summary_output)),
            "monitor_budget_effective_support": int(len(support_output)),
        },
    }
    (provenance / "monitor_budget_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (provenance / "source_config.sha256").write_text(
        f"{_sha256(config_path)}  {config_path}\n"
    )


if __name__ == "__main__":
    main()
