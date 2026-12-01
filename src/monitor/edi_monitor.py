"""Calibrate and evaluate Explanation Drift Index (EDI) alert thresholds.

Calibration rows must be disjoint from validation and temporal-evaluation rows.
The monitor reports threshold-response curves and benchmark exceedance rates.
It does not treat benchmark protocols as labeled operational incidents.
"""

from __future__ import annotations

from src.stats.reporting import DESCRIPTIVE_STATUS, unavailable_interval

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.common.config import read_yaml


DEFAULT_PERCENTILES = (60.0, 70.0, 80.0, 90.0, 95.0)
BASELINE_PAIR_TYPE = "within_period_cross_seed"


def _as_id_set(values: Sequence[str] | None) -> set[str]:
    return {str(value) for value in (values or []) if str(value)}


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"Stability table is missing required columns: {missing}")


def _filter_configs(df: pd.DataFrame, config_ids: Sequence[str] | None) -> pd.DataFrame:
    selected = _as_id_set(config_ids)
    if not selected:
        return df.copy()
    _require_columns(df, ["config_id_t1", "config_id_t2"])
    return df[
        df["config_id_t1"].astype(str).isin(selected)
        & df["config_id_t2"].astype(str).isin(selected)
    ].copy()


def _run_ids(df: pd.DataFrame) -> set[str]:
    ids: set[str] = set()
    for column in ("run_id_t1", "run_id_t2"):
        if column in df.columns:
            ids.update(df[column].dropna().astype(str))
    return ids




def select_calibration_rows(
    stability_df: pd.DataFrame,
    *,
    protocol_id: str = "S1_in_time",
    config_ids: Sequence[str] | None = None,
    method: str = "shap",
    metric: str = "edi",
    pair_type: str = BASELINE_PAIR_TYPE,
) -> pd.DataFrame:
    """Select the declared, within-period baseline calibration rows."""
    _require_columns(stability_df, ["dataset_id", "model_name", "method", "protocol_id", metric])
    calibration = stability_df[
        (stability_df["method"].astype(str) == method)
        & (stability_df["protocol_id"].astype(str) == protocol_id)
    ].copy()
    if "pair_type" in calibration.columns:
        calibration = calibration[calibration["pair_type"].astype(str) == pair_type].copy()
    elif pair_type:
        raise ValueError("Stability table has no pair_type column required for strict calibration")
    calibration = _filter_configs(calibration, config_ids)
    calibration = calibration[calibration[metric].notna()].copy()
    if calibration.empty:
        raise ValueError(
            "No monitor calibration rows matched "
            f"protocol={protocol_id!r}, configs={list(config_ids or [])!r}, "
            f"method={method!r}, pair_type={pair_type!r}"
        )
    return calibration


def calibrate_thresholds(
    calibration_df: pd.DataFrame,
    *,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    metric: str = "edi",
    calibration_config_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute per-dataset, per-model thresholds for each requested percentile."""
    _require_columns(calibration_df, ["dataset_id", "model_name", metric])
    pct_values = sorted({float(value) for value in percentiles})
    if not pct_values or any(value <= 0.0 or value >= 100.0 for value in pct_values):
        raise ValueError("Monitor percentiles must be strictly between 0 and 100")

    rows: list[dict[str, object]] = []
    for (dataset_id, model_name), group in calibration_df.groupby(
        ["dataset_id", "model_name"], sort=True
    ):
        values = group[metric].dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        for percentile in pct_values:
            rows.append(
                {
                    "dataset_id": str(dataset_id),
                    "model_name": str(model_name),
                    "percentile": percentile,
                    "threshold": float(np.percentile(values, percentile)),
                    "n_calibration": int(values.size),
                    "calibration_config_ids": ";".join(sorted(_as_id_set(calibration_config_ids))),
                    "calibration_pair_type": BASELINE_PAIR_TYPE,
                    "n_calibration_runs": int(len(_run_ids(group))),
                }
            )
    thresholds = pd.DataFrame(rows)
    if thresholds.empty:
        raise ValueError("No per-model EDI thresholds could be calibrated")
    return thresholds


def calibrate_threshold(
    stability_df: pd.DataFrame,
    *,
    protocol_id: str = "S1_in_time",
    method: str = "shap",
    metric: str = "edi",
    percentile: float = 80.0,
    config_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Backward-compatible single-percentile calibration entry point."""
    calibration = select_calibration_rows(
        stability_df,
        protocol_id=protocol_id,
        config_ids=config_ids,
        method=method,
        metric=metric,
    )
    result = calibrate_thresholds(
        calibration,
        percentiles=[percentile],
        metric=metric,
        calibration_config_ids=config_ids,
    )
    return result.rename(columns={"n_calibration": "n_baseline"})


def build_evaluation_rows(
    stability_df: pd.DataFrame,
    *,
    calibration_df: pd.DataFrame,
    validation_config_ids: Sequence[str],
    evaluation_config_ids: Sequence[str] | None = None,
    method: str = "shap",
    metric: str = "edi",
    require_disjoint: bool = True,
) -> pd.DataFrame:
    """Build disjoint baseline-validation and temporal-shift evaluation rows."""
    _require_columns(stability_df, ["dataset_id", "model_name", "method", "protocol_id", metric])
    method_rows = stability_df[
        (stability_df["method"].astype(str) == method) & stability_df[metric].notna()
    ].copy()

    validation = method_rows[method_rows["protocol_id"].astype(str) == "S1_in_time"].copy()
    if "pair_type" in validation.columns:
        validation = validation[
            validation["pair_type"].astype(str) == BASELINE_PAIR_TYPE
        ].copy()
    validation = _filter_configs(validation, validation_config_ids)
    validation["evaluation_scope"] = "baseline_validation"

    temporal = method_rows[method_rows["protocol_id"].astype(str) != "S1_in_time"].copy()
    temporal = _filter_configs(temporal, evaluation_config_ids)
    temporal["evaluation_scope"] = "temporal_shift"

    evaluation = pd.concat([validation, temporal], ignore_index=True)
    if validation.empty:
        raise ValueError(
            "No disjoint S1 validation rows matched "
            f"configs={list(validation_config_ids)!r}"
        )
    if temporal.empty:
        raise ValueError("No S2/S3 temporal evaluation rows matched the requested configuration set")

    overlap = _run_ids(calibration_df).intersection(_run_ids(evaluation))
    if require_disjoint and overlap:
        preview = sorted(overlap)[:5]
        raise ValueError(
            "Monitor calibration and evaluation reuse trained runs; "
            f"overlap_count={len(overlap)}, examples={preview}"
        )
    return evaluation


def evaluate_alerts(
    stability_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    *,
    protocol_id: str | None = None,
    method: str = "shap",
    metric: str = "edi",
) -> pd.DataFrame:
    """Evaluate per-protocol threshold exceedance without inferential intervals."""
    _require_columns(stability_df, ["dataset_id", "model_name", "protocol_id", metric])
    evaluation = stability_df.copy()
    if "method" in evaluation.columns:
        evaluation = evaluation[evaluation["method"].astype(str) == method].copy()
    if protocol_id is not None:
        evaluation = evaluation[evaluation["protocol_id"].astype(str) == protocol_id].copy()
    if "evaluation_scope" not in evaluation.columns:
        evaluation["evaluation_scope"] = np.where(
            evaluation["protocol_id"].astype(str) == "S1_in_time",
            "baseline_validation",
            "temporal_shift",
        )

    rows: list[dict[str, object]] = []
    for _, threshold_row in thresholds_df.iterrows():
        dataset_id = str(threshold_row["dataset_id"])
        model_name = str(threshold_row["model_name"])
        threshold = float(threshold_row["threshold"])
        selected = evaluation[
            (evaluation["dataset_id"].astype(str) == dataset_id)
            & (evaluation["model_name"].astype(str) == model_name)
        ]
        group_columns = ["protocol_id", "evaluation_scope"]
        if "config_id_t2" in selected.columns:
            group_columns.append("config_id_t2")
        for group_key, group in selected.groupby(group_columns, sort=True):
            if len(group_columns) == 3:
                proto, scope, config_id = group_key
            else:
                proto, scope = group_key
                config_id = ""
            values = group[metric].dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            n_alerts = int(np.sum(values > threshold))
            low, high = unavailable_interval(n_alerts, int(values.size))
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "model_name": model_name,
                    "percentile": float(threshold_row["percentile"]),
                    "reporting_status": DESCRIPTIVE_STATUS,
                    "threshold": threshold,
                    "protocol_id": str(proto),
                    "config_id": str(config_id),
                    "evaluation_scope": str(scope),
                    "n_evaluated": int(values.size),
                    "n_evaluation_runs": int(len(_run_ids(group))),
                    "n_alerts": n_alerts,
                    "alert_rate": n_alerts / values.size,
                    "alert_rate_ci_low": low,
                    "alert_rate_ci_high": high,
                    "alert_pct": round(n_alerts / values.size * 100.0, 1),
                    "alerts_per_100_class_window_pairs": n_alerts / values.size * 100.0,
                }
            )
    return pd.DataFrame(rows)


def benchmark_exceedance_summary(
    evaluation_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    *,
    metric: str = "edi",
) -> pd.DataFrame:
    """Summarize threshold exceedance burden by benchmark evaluation scope.

    S1 validation rows estimate held-out baseline burden, while S2/S3 rows
    quantify exceedance under temporal shift. The scopes are not operational
    incident labels, so classification metrics are deliberately not computed.
    """
    rows: list[dict[str, object]] = []
    for _, threshold_row in thresholds_df.iterrows():
        dataset_id = str(threshold_row["dataset_id"])
        model_name = str(threshold_row["model_name"])
        threshold = float(threshold_row["threshold"])
        selected = evaluation_df[
            (evaluation_df["dataset_id"].astype(str) == dataset_id)
            & (evaluation_df["model_name"].astype(str) == model_name)
        ].copy()
        selected = selected[selected[metric].notna()]
        if selected.empty:
            continue
        baseline = selected[
            selected["evaluation_scope"].astype(str) == "baseline_validation"
        ]
        temporal = selected[selected["evaluation_scope"].astype(str) == "temporal_shift"]
        n_baseline = int(len(baseline))
        n_temporal = int(len(temporal))
        baseline_exceedances = int(
            np.sum(baseline[metric].to_numpy(dtype=float) > threshold)
        )
        temporal_exceedances = int(
            np.sum(temporal[metric].to_numpy(dtype=float) > threshold)
        )
        baseline_rate = baseline_exceedances / n_baseline if n_baseline else np.nan
        temporal_rate = temporal_exceedances / n_temporal if n_temporal else np.nan
        baseline_low, baseline_high = unavailable_interval(baseline_exceedances, n_baseline)
        temporal_low, temporal_high = unavailable_interval(temporal_exceedances, n_temporal)
        rows.append(
            {
                "dataset_id": dataset_id,
                "model_name": model_name,
                "percentile": float(threshold_row["percentile"]),
                "reporting_status": DESCRIPTIVE_STATUS,
                "threshold": threshold,
                "n_baseline_validation_pairs": n_baseline,
                "n_baseline_validation_runs": int(len(_run_ids(baseline))),
                "n_baseline_validation_exceedances": baseline_exceedances,
                "baseline_validation_exceedance_rate": baseline_rate,
                "baseline_validation_exceedance_ci_low": baseline_low,
                "baseline_validation_exceedance_ci_high": baseline_high,
                "baseline_validation_alerts_per_100_pairs": baseline_rate * 100.0,
                "n_temporal_shift_pairs": n_temporal,
                "n_temporal_shift_runs": int(len(_run_ids(temporal))),
                "n_temporal_shift_exceedances": temporal_exceedances,
                "temporal_shift_exceedance_rate": temporal_rate,
                "temporal_shift_exceedance_ci_low": temporal_low,
                "temporal_shift_exceedance_ci_high": temporal_high,
                "temporal_shift_alerts_per_100_pairs": temporal_rate * 100.0,
                "temporal_minus_baseline_exceedance_rate": temporal_rate - baseline_rate,
                "interpretation": (
                    "Benchmark threshold-exceedance burden; no operational incident labels "
                    "are available"
                ),
            }
        )
    return pd.DataFrame(rows)


def _derived_output_path(output_path: Path, suffix: str) -> Path:
    stem = output_path.stem
    if stem.endswith("_alerts"):
        stem = stem[: -len("_alerts")]
    return output_path.with_name(f"{stem}_{suffix}.csv")


def run_monitor(
    stability_path: str | Path,
    *,
    baseline_protocol: str = "S1_in_time",
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    percentile: float | None = None,
    calibration_config_ids: Sequence[str] | None = None,
    validation_config_ids: Sequence[str] | None = None,
    evaluation_config_ids: Sequence[str] | None = None,
    method: str = "shap",
    metric: str = "edi",
    output_path: str | Path | None = None,
    require_disjoint: bool = True,
) -> pd.DataFrame:
    """Run disjoint calibration, threshold sweep, and monitor evaluation."""
    stability_df = pd.read_csv(stability_path)
    if percentile is not None:
        percentiles = [float(percentile)]
    calibration_ids = list(calibration_config_ids or [])
    validation_ids = list(validation_config_ids or [])
    if not calibration_ids or not validation_ids:
        raise ValueError(
            "Strict monitor evaluation requires non-empty, disjoint "
            "calibration_config_ids and validation_config_ids"
        )
    if _as_id_set(calibration_ids).intersection(_as_id_set(validation_ids)):
        raise ValueError("Calibration and validation configuration IDs must be disjoint")

    calibration = select_calibration_rows(
        stability_df,
        protocol_id=baseline_protocol,
        config_ids=calibration_ids,
        method=method,
        metric=metric,
    )
    thresholds = calibrate_thresholds(
        calibration,
        percentiles=percentiles,
        metric=metric,
        calibration_config_ids=calibration_ids,
    )
    evaluation = build_evaluation_rows(
        stability_df,
        calibration_df=calibration,
        validation_config_ids=validation_ids,
        evaluation_config_ids=evaluation_config_ids,
        method=method,
        metric=metric,
        require_disjoint=require_disjoint,
    )
    alerts = evaluate_alerts(evaluation, thresholds, method=method, metric=metric)
    exceedance_summary = benchmark_exceedance_summary(
        evaluation,
        thresholds,
        metric=metric,
    )

    print(
        "EDI Monitor threshold sweep "
        f"(calibration={calibration_ids}, validation={validation_ids})"
    )
    print("=" * 78)
    print(
        alerts.pivot_table(
            index=["dataset_id", "model_name", "percentile", "protocol_id"],
            columns="config_id",
            values="alert_pct",
            aggfunc="first",
        ).to_string()
    )
    print(
        "\nBenchmark exceedance summaries report held-out S1 and temporal-shift "
        "alert burden. They are not incident-detection performance metrics."
    )

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        alerts.to_csv(output, index=False)
        thresholds.to_csv(_derived_output_path(output, "thresholds"), index=False)
        exceedance_summary.to_csv(
            _derived_output_path(output, "benchmark_exceedance"), index=False
        )
        print(f"\nSaved monitor outputs under {output.parent}")

    return alerts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EDI Monitor: calibrate and evaluate explanation-drift thresholds"
    )
    parser.add_argument("--stability-csv", default=None, help="Path to stability_metrics.csv")
    parser.add_argument(
        "--experiment-config",
        default=None,
        help="Experiment YAML containing output_root and monitor settings",
    )
    parser.add_argument("--baseline-protocol", default="S1_in_time")
    parser.add_argument(
        "--percentiles",
        nargs="+",
        type=float,
        default=list(DEFAULT_PERCENTILES),
        help="Threshold percentiles (default: 60 70 80 90 95)",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=None,
        help="Deprecated single-percentile alias; overrides --percentiles",
    )
    parser.add_argument("--calibration-config-id", action="append", default=None)
    parser.add_argument("--validation-config-id", action="append", default=None)
    parser.add_argument("--evaluation-config-id", action="append", default=None)
    parser.add_argument("--method", default="shap")
    parser.add_argument("--metric", default="edi")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--allow-run-overlap",
        action="store_true",
        help="Allow calibration and evaluation to share runs. The benchmark keeps them disjoint.",
    )
    args = parser.parse_args()

    monitor_cfg: dict[str, object] = {}
    stability_csv = args.stability_csv
    output_path = args.output
    if args.experiment_config:
        experiment_cfg = read_yaml(args.experiment_config)
        monitor_cfg = dict(experiment_cfg.get("monitor", {}) or {})
        output_root = Path(experiment_cfg.get("output_root", ".")).resolve()
        stability_csv = stability_csv or str(
            output_root / "results" / "tables" / "stability_metrics.csv"
        )
        output_path = output_path or str(
            output_root / "results" / "tables" / "edi_monitor_alerts.csv"
        )
    if not stability_csv:
        parser.error("one of --stability-csv or --experiment-config is required")

    calibration_ids = args.calibration_config_id or monitor_cfg.get(
        "calibration_config_ids", []
    )
    validation_ids = args.validation_config_id or monitor_cfg.get(
        "validation_config_ids", []
    )
    evaluation_ids = args.evaluation_config_id or monitor_cfg.get(
        "evaluation_config_ids", None
    )
    percentiles = (
        args.percentiles
        if args.percentiles != list(DEFAULT_PERCENTILES) or not monitor_cfg
        else monitor_cfg.get("percentiles", list(DEFAULT_PERCENTILES))
    )

    run_monitor(
        stability_csv,
        baseline_protocol=args.baseline_protocol,
        percentiles=percentiles,
        percentile=args.percentile,
        calibration_config_ids=calibration_ids,
        validation_config_ids=validation_ids,
        evaluation_config_ids=evaluation_ids,
        method=args.method,
        metric=args.metric,
        output_path=output_path,
        require_disjoint=not args.allow_run_overlap,
    )


if __name__ == "__main__":
    main()
