from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as pat

from src.common.config import read_yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_OUTPUT_PREFIX = Path("revision_runs/v2")


def _calendar_period_bounds_utc(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the half-open UTC calendar interval encoded by a CESNET period label."""
    parts = str(period).split("-")
    if len(parts) == 3 and parts[0] == "M":
        year = int(parts[1])
        month = int(parts[2])
        start = pd.Timestamp(year=year, month=month, day=1)
        return start, start + pd.offsets.MonthBegin(1)
    if len(parts) == 3 and parts[0] == "W":
        year = int(parts[1])
        week = int(parts[2])
        start = pd.Timestamp(date.fromisocalendar(year, week, 1))
        return start, start + pd.Timedelta(days=7)
    raise ValueError(f"Unsupported calendar period label for timestamp validation: {period}")


def _validate_period_timestamp_bounds(
    period_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    *,
    expected_periods: list[str],
    tolerance_hours: float,
) -> dict[str, dict[str, str]]:
    if tolerance_hours < 0:
        raise ValueError("period_boundary_tolerance_hours must be non-negative")
    tolerance = pd.Timedelta(hours=float(tolerance_hours))
    report: dict[str, dict[str, str]] = {}
    violations: dict[str, dict[str, str]] = {}
    for period in expected_periods:
        if period not in period_ranges:
            raise ValueError(f"Timestamp range is absent for period {period}")
        observed_min, observed_max = period_ranges[period]
        expected_start, expected_end = _calendar_period_bounds_utc(period)
        lower = expected_start - tolerance
        upper = expected_end + tolerance
        row = {
            "observed_min": observed_min.isoformat(),
            "observed_max": observed_max.isoformat(),
            "expected_start_utc": expected_start.isoformat(),
            "expected_end_utc_exclusive": expected_end.isoformat(),
        }
        report[period] = row
        if observed_min < lower or observed_max >= upper:
            violations[period] = row
    if violations:
        raise ValueError(
            "Timestamp ranges are inconsistent with declared calendar periods "
            f"(UTC, tolerance={tolerance_hours:g}h): {violations}"
        )
    return report


def _repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_output_root(raw_output_root: Any) -> Path:
    if raw_output_root is None:
        raise ValueError("Revision configs must declare output_root")
    relative = Path(str(raw_output_root))
    if relative.is_absolute():
        raise ValueError("Revision output_root must be repository-relative")
    try:
        relative.relative_to(REQUIRED_OUTPUT_PREFIX)
    except ValueError as exc:
        raise ValueError(
            f"Revision output_root must be below {REQUIRED_OUTPUT_PREFIX}/, got {relative}"
        ) from exc
    resolved = (REPOSITORY_ROOT / relative).resolve()
    resolved.relative_to(REPOSITORY_ROOT.resolve())
    return resolved


def _validate_feature_schema(dataset: dict[str, Any]) -> dict[str, Any]:
    feature_path = _repository_path(dataset["feature_path"])
    index_path = _repository_path(dataset["index_path"])
    if not feature_path.exists() or not index_path.exists():
        raise FileNotFoundError(
            f"Dataset files are missing: feature={feature_path.exists()}, index={index_path.exists()}"
        )
    policy = dataset.get("feature_policy", {}) or {}
    include = [str(value) for value in policy.get("include", [])]
    exclude = [str(value) for value in policy.get("exclude", [])]
    if not include:
        raise ValueError("Revision datasets require an explicit feature_policy.include")
    if set(include).intersection(exclude):
        raise ValueError("Feature include/exclude policies overlap")
    if "ID" in include or str(dataset.get("id_col", "sample_id")) in include:
        raise ValueError("Raw identifiers cannot be included as model features")

    parquet = pq.ParquetFile(feature_path)
    schema = parquet.schema_arrow
    names = set(schema.names)
    missing = sorted(set(include).difference(names))
    missing_excluded = sorted(set(exclude).difference(names))
    if missing or missing_excluded:
        raise ValueError(
            f"Feature schema mismatch: missing included={missing}, missing excluded={missing_excluded}"
        )
    numeric = {
        field.name
        for field in schema
        if pat.is_integer(field.type)
        or pat.is_floating(field.type)
        or pat.is_decimal(field.type)
        or pat.is_boolean(field.type)
    }
    non_numeric = sorted(set(include).difference(numeric))
    accounted = set(include) | set(exclude)
    id_col = str(dataset.get("id_col", "sample_id"))
    unexpected_numeric = sorted(numeric.difference(accounted | {id_col}))
    if non_numeric or unexpected_numeric:
        raise ValueError(
            f"Feature policy mismatch: non_numeric={non_numeric}, "
            f"unexpected_numeric={unexpected_numeric}"
        )
    return {
        "feature_path": str(feature_path),
        "index_path": str(index_path),
        "n_primary_features": len(include),
        "feature_policy_name": policy.get("name"),
        "parquet_rows": int(parquet.metadata.num_rows),
    }


def _validate_label_profile(dataset: dict[str, Any], *, parquet_rows: int) -> dict[str, Any]:
    policy = dataset.get("label_policy", {}) or {}
    if str(policy.get("name", "")) != "reference-period-fixed-v1":
        raise ValueError("Revision datasets require reference-period-fixed-v1 labels")
    expected_classes = int(policy.get("expected_classes", 0))
    expected_periods = [str(value) for value in policy.get("expected_periods", [])]
    if expected_classes <= 1 or not expected_periods:
        raise ValueError("Label policy must declare expected_classes and expected_periods")

    fixed_manifest_path = _repository_path(policy["fixed_classes_manifest"])
    fixed_manifest = json.loads(fixed_manifest_path.read_text(encoding="utf-8"))
    manifest_key = str(policy.get("manifest_key", dataset["dataset_id"]))
    fixed_entry = fixed_manifest.get(manifest_key, {})
    fixed_classes = [str(value) for value in fixed_entry.get("known_apps", [])]
    if len(fixed_classes) != expected_classes or len(set(fixed_classes)) != expected_classes:
        raise ValueError("Frozen class manifest does not match expected_classes")
    fixed_hash = hashlib.sha256(
        ("\n".join(fixed_classes) + "\n").encode("utf-8")
    ).hexdigest()
    if fixed_hash != str(fixed_entry.get("sha256", "")):
        raise ValueError("Frozen class-manifest hash mismatch")
    if str(fixed_entry.get("reference_period")) != str(policy.get("reference_period")):
        raise ValueError("Frozen class-manifest reference period mismatch")

    export_manifest_path = _repository_path(dataset["export_manifest_path"])
    if not export_manifest_path.exists():
        raise FileNotFoundError(f"Dataset export manifest is missing: {export_manifest_path}")
    export_manifest = json.loads(export_manifest_path.read_text(encoding="utf-8"))
    encoded_mapping = export_manifest.get("encoded_label_mapping", {})
    expected_mapping = {str(index): value for index, value in enumerate(fixed_classes)}
    if encoded_mapping != expected_mapping:
        raise ValueError("Exported encoded-label mapping differs from the frozen class list")
    if [str(value) for value in export_manifest.get("periods", [])] != expected_periods:
        raise ValueError("Exported periods differ from label_policy.expected_periods")
    analysis_window_policy = dataset.get("analysis_window_policy", {}) or {}
    if export_manifest.get("analysis_window_policy", {}) != analysis_window_policy:
        raise ValueError("Exported analysis-window policy differs from dataset configuration")
    source_provenance = export_manifest.get("source_data_provenance", {}) or {}
    database_path = Path(str(source_provenance.get("database_path", "")))
    servicemap_path = Path(str(source_provenance.get("servicemap_path", "")))
    if not database_path.is_file() or not servicemap_path.is_file():
        raise ValueError("Export source database or servicemap is unavailable")
    if database_path.stat().st_size != int(source_provenance.get("database_size_bytes", -1)):
        raise ValueError("Export source database size differs from its recorded provenance")
    if servicemap_path.stat().st_size != int(source_provenance.get("servicemap_size_bytes", -1)):
        raise ValueError("Export source servicemap size differs from its recorded provenance")
    if _sha256(servicemap_path) != str(source_provenance.get("servicemap_sha256", "")):
        raise ValueError("Export source servicemap hash differs from its recorded provenance")

    index_path = _repository_path(dataset["index_path"])
    label_col = str(dataset.get("label_col", "label"))
    period_col = str(dataset.get("period_col", "period"))
    timestamp_col = str(dataset.get("time_col", "timestamp"))
    timestamp_policy = dataset.get("timestamp_policy", {}) or {}
    require_timestamps = bool(timestamp_policy.get("require_non_null", False))
    read_columns = [label_col, period_col]
    if require_timestamps:
        read_columns.append(timestamp_col)
    index_rows = 0
    observed_labels: set[int] = set()
    observed_periods: set[str] = set()
    timestamp_non_null = 0
    timestamp_min: pd.Timestamp | None = None
    timestamp_max: pd.Timestamp | None = None
    period_dates: dict[str, set[str]] = {period: set() for period in expected_periods}
    period_timestamp_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for chunk in pd.read_csv(
        index_path,
        usecols=read_columns,
        chunksize=500_000,
        dtype={period_col: "string"},
    ):
        index_rows += len(chunk)
        numeric_labels = pd.to_numeric(chunk[label_col], errors="raise")
        if not (numeric_labels % 1 == 0).all():
            raise ValueError("Encoded dataset labels must be integers")
        observed_labels.update(int(value) for value in numeric_labels.unique())
        observed_periods.update(str(value) for value in chunk[period_col].dropna().unique())
        if require_timestamps:
            parsed = pd.to_datetime(chunk[timestamp_col], errors="coerce")
            valid = parsed.notna()
            timestamp_non_null += int(valid.sum())
            if not valid.all():
                raise ValueError("Required dataset timestamps contain missing or invalid values")
            chunk_min = parsed.min()
            chunk_max = parsed.max()
            timestamp_min = chunk_min if timestamp_min is None else min(timestamp_min, chunk_min)
            timestamp_max = chunk_max if timestamp_max is None else max(timestamp_max, chunk_max)
            date_values = parsed.dt.strftime("%Y-%m-%d")
            for period, values in date_values.groupby(chunk[period_col]):
                period_dates.setdefault(str(period), set()).update(str(value) for value in values)
            for period, values in parsed.groupby(chunk[period_col]):
                key = str(period)
                observed_min = values.min()
                observed_max = values.max()
                if key in period_timestamp_ranges:
                    prior_min, prior_max = period_timestamp_ranges[key]
                    observed_min = min(prior_min, observed_min)
                    observed_max = max(prior_max, observed_max)
                period_timestamp_ranges[key] = (observed_min, observed_max)
    expected_labels = set(range(expected_classes))
    if observed_labels != expected_labels:
        raise ValueError(
            f"Encoded label universe mismatch: observed={sorted(observed_labels)}, "
            f"expected={sorted(expected_labels)}"
        )
    if observed_periods != set(expected_periods):
        raise ValueError(
            f"Index periods mismatch: observed={sorted(observed_periods)}, "
            f"expected={sorted(expected_periods)}"
        )
    if index_rows != int(parquet_rows):
        raise ValueError(f"Index/parquet row mismatch: {index_rows} != {parquet_rows}")
    if int(export_manifest.get("index_rows", -1)) != index_rows:
        raise ValueError("Export manifest index row count is stale")
    if int(export_manifest.get("feature_rows", -1)) != int(parquet_rows):
        raise ValueError("Export manifest feature row count is stale")
    timestamp_report: dict[str, Any] | None = None
    if require_timestamps:
        if timestamp_non_null != index_rows:
            raise ValueError("Required timestamp coverage is incomplete")
        if int(export_manifest.get("non_null_timestamp_rows", -1)) != timestamp_non_null:
            raise ValueError("Export manifest timestamp row count is stale")
        if timestamp_min is None or timestamp_max is None:
            raise ValueError("Required dataset timestamps are empty")
        min_year = int(timestamp_policy.get("min_year", timestamp_min.year))
        max_year = int(timestamp_policy.get("max_year", timestamp_max.year))
        if timestamp_min.year < min_year or timestamp_max.year > max_year:
            raise ValueError(
                "Dataset timestamps fall outside the declared year range: "
                f"{timestamp_min}--{timestamp_max} vs {min_year}--{max_year}"
            )
        min_unique_dates = int(timestamp_policy.get("min_unique_dates_per_period", 1))
        sparse_periods = {
            period: len(period_dates.get(period, set()))
            for period in expected_periods
            if len(period_dates.get(period, set())) < min_unique_dates
        }
        if sparse_periods:
            raise ValueError(f"Insufficient timestamp dates by period: {sparse_periods}")
        validate_period_boundaries = bool(
            timestamp_policy.get("validate_period_boundaries", False)
        )
        period_bounds_report: dict[str, dict[str, str]] | None = None
        if validate_period_boundaries:
            time_basis = str(timestamp_policy.get("time_basis", "UTC")).upper()
            if time_basis != "UTC":
                raise ValueError(
                    "Revision timestamp period-boundary validation currently requires UTC"
                )
            period_bounds_report = _validate_period_timestamp_bounds(
                period_timestamp_ranges,
                expected_periods=expected_periods,
                tolerance_hours=float(
                    timestamp_policy.get("period_boundary_tolerance_hours", 0)
                ),
            )
        timestamp_report = {
            "policy_name": timestamp_policy.get("name"),
            "time_basis": timestamp_policy.get("time_basis", "UTC"),
            "non_null_rows": timestamp_non_null,
            "min": timestamp_min.isoformat(),
            "max": timestamp_max.isoformat(),
            "unique_dates_by_period": {
                period: len(period_dates.get(period, set())) for period in expected_periods
            },
            "period_boundary_tolerance_hours": float(
                timestamp_policy.get("period_boundary_tolerance_hours", 0)
            ),
            "period_bounds": period_bounds_report,
        }
    return {
        "label_policy_name": policy["name"],
        "reference_period": str(policy["reference_period"]),
        "fixed_class_sha256": fixed_hash,
        "n_classes": len(observed_labels),
        "encoded_labels": sorted(observed_labels),
        "periods": expected_periods,
        "analysis_window_policy": analysis_window_policy,
        "index_rows": index_rows,
        "timestamps": timestamp_report,
        "export_manifest_path": str(export_manifest_path),
        "source_data_provenance": source_provenance,
    }


def _model_inventory(experiment: dict[str, Any]) -> tuple[list[dict[str, str]], bool]:
    inventory: list[dict[str, str]] = []
    ids: set[str] = set()
    requires_cuda = False
    for config_value in experiment.get("model_configs", []):
        model_path = _repository_path(config_value)
        model = read_yaml(model_path)
        family = str(model["model_name"])
        model_id = str(model.get("model_id", family))
        if model_id in ids:
            raise ValueError(f"Duplicate model_id in experiment: {model_id}")
        ids.add(model_id)
        device = str((model.get("fixed_params", {}) or {}).get("device", ""))
        requires_cuda = requires_cuda or (family == "mlp" and device.startswith("cuda"))
        inventory.append(
            {
                "model_id": model_id,
                "model_family": family,
                "config": str(model_path),
            }
        )
    if not inventory:
        raise ValueError("Experiment has no model_configs")
    return inventory, requires_cuda


def _validate_monitor(experiment: dict[str, Any]) -> dict[str, list[str]] | None:
    monitor = experiment.get("monitor")
    if not monitor:
        return None
    calibration = {str(value) for value in monitor.get("calibration_config_ids", [])}
    validation = {str(value) for value in monitor.get("validation_config_ids", [])}
    evaluation = {str(value) for value in monitor.get("evaluation_config_ids", [])}
    if not calibration or not validation:
        raise ValueError("Monitor requires non-empty calibration and validation configs")
    if calibration & validation or calibration & evaluation:
        raise ValueError("Monitor calibration configs must be disjoint from all evaluation configs")
    allowed = {str(value) for value in experiment.get("allowed_config_ids", [])}
    unknown = sorted((calibration | validation | evaluation).difference(allowed))
    if unknown:
        raise ValueError(f"Monitor references configs outside allowed_config_ids: {unknown}")
    return {
        "calibration": sorted(calibration),
        "validation": sorted(validation),
        "evaluation": sorted(evaluation),
    }


def validate_dataset_contract(dataset_config: str | Path) -> dict[str, Any]:
    config_path = _repository_path(dataset_config).resolve()
    dataset = read_yaml(config_path)
    report = _validate_feature_schema(dataset)
    report["labels"] = _validate_label_profile(
        dataset,
        parquet_rows=int(report["parquet_rows"]),
    )
    return {
        "status": "passed",
        "dataset_config": str(config_path),
        "dataset_config_sha256": _sha256(config_path),
        "dataset_id": dataset.get("dataset_id"),
        "dataset": report,
    }


def run_preflight(config_path: str | Path) -> dict[str, Any]:
    config = _repository_path(config_path).resolve()
    experiment = read_yaml(config)
    output_root = _validate_output_root(experiment.get("output_root"))
    dataset_contract = validate_dataset_contract(experiment["dataset_config"])
    dataset = read_yaml(Path(dataset_contract["dataset_config"]))
    dataset_report = dataset_contract["dataset"]
    models, requires_cuda = _model_inventory(experiment)
    monitor = _validate_monitor(experiment)
    explanation_manifest_n_per_class = int(
        experiment.get("explanation_manifest_n_per_class", 0)
    )
    explain_cfg = experiment.get("explain", {}) or {}
    required_explanation_n_per_class = int(explain_cfg.get("n_per_class", 0))
    overrides = explain_cfg.get("shap_n_per_class_override", {}) or {}
    if overrides:
        required_explanation_n_per_class = max(
            required_explanation_n_per_class,
            *(int(value) for value in overrides.values()),
        )
    budget_cfg = experiment.get("shap_budget_analysis", {}) or {}
    if bool(budget_cfg.get("enabled", False)):
        budgets = [int(value) for value in budget_cfg.get("budgets", [])]
        n_classes = int((dataset.get("label_policy", {}) or {}).get("expected_classes", 0))
        if budgets and n_classes > 0:
            required_explanation_n_per_class = max(
                required_explanation_n_per_class,
                int((max(budgets) + n_classes - 1) // n_classes),
            )
    if explanation_manifest_n_per_class < required_explanation_n_per_class:
        raise ValueError(
            "explanation_manifest_n_per_class is below the configured attribution "
            f"requirement: {explanation_manifest_n_per_class} < "
            f"{required_explanation_n_per_class}"
        )

    model_families = {str(model["model_family"]) for model in models}
    ig_audit_report: dict[str, Any] | None = None
    if "mlp" in model_families:
        if not bool(explain_cfg.get("enable_integrated_gradients", False)):
            raise ValueError("MLP revision experiments must enable Integrated Gradients")
        if int(explain_cfg.get("integrated_gradients_steps", 0)) < 2:
            raise ValueError("Integrated Gradients requires at least two configured steps")
        if int(experiment.get("manifest_min_per_class", 0)) < 1:
            raise ValueError("MLP revision experiments must reserve each available class")
        gates = experiment.get("integrated_gradients_audit", {}) or {}
        required_gates = {
            "max_mean_completeness_error",
            "max_single_completeness_error",
            "max_repeatability_abs_difference",
            "min_repeatability_samples",
            "min_sampled_class_coverage",
        }
        missing_gates = sorted(required_gates.difference(gates))
        if missing_gates:
            raise ValueError(f"Integrated Gradients audit gates are missing: {missing_gates}")
        if not 0.0 < float(gates["min_sampled_class_coverage"]) <= 1.0:
            raise ValueError("Integrated Gradients sampled-class coverage gate is invalid")
        if int(gates["min_repeatability_samples"]) < 1:
            raise ValueError("Integrated Gradients repeatability sample gate is invalid")
        for key in (
            "max_mean_completeness_error",
            "max_single_completeness_error",
            "max_repeatability_abs_difference",
        ):
            if float(gates[key]) < 0.0:
                raise ValueError(f"Integrated Gradients gate {key} must be non-negative")
        ig_audit_report = {key: gates[key] for key in sorted(required_gates)}

    torch_report: dict[str, Any] = {"required": requires_cuda}
    if requires_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by the MLP config but is unavailable")
        torch_report.update(
            {
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(0),
                "device_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            }
        )

    free_bytes = shutil.disk_usage(REPOSITORY_ROOT).free
    min_free_gib = float((experiment.get("preflight", {}) or {}).get("min_free_gib", 10.0))
    if free_bytes < min_free_gib * (1024**3):
        raise RuntimeError(
            f"Insufficient free disk: {free_bytes / 1024**3:.1f} GiB < {min_free_gib:.1f} GiB"
        )

    report = {
        "status": "passed",
        "config": str(config),
        "config_sha256": _sha256(config),
        "analysis_version": experiment.get("analysis_version"),
        "output_root": str(output_root),
        "dataset_id": dataset.get("dataset_id"),
        "dataset": dataset_report,
        "models": models,
        "seed_list": [int(value) for value in experiment.get("seed_list", [])],
        "allowed_config_ids": [str(value) for value in experiment.get("allowed_config_ids", [])],
        "planned_classifier_runs": int(
            len(models)
            * len(experiment.get("seed_list", []))
            * len(experiment.get("allowed_config_ids", []))
        ),
        "monitor": monitor,
        "explanation_manifest_n_per_class": explanation_manifest_n_per_class,
        "required_explanation_n_per_class": required_explanation_n_per_class,
        "integrated_gradients_audit": ig_audit_report,
        "cuda": torch_report,
        "free_disk_gib": free_bytes / (1024**3),
        "python": sys.version,
        "platform": platform.platform(),
    }
    provenance = output_root / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    (provenance / "preflight.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset inputs and experiment settings")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="Experiment configuration")
    group.add_argument("--dataset-config", help="Dataset configuration to validate")
    args = parser.parse_args()
    if args.dataset_config:
        report = validate_dataset_contract(args.dataset_config)
    else:
        report = run_preflight(args.config)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
