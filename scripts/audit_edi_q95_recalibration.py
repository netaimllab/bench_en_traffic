#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import read_yaml


IDENTITY_COLUMNS = [
    "method",
    "dataset_id",
    "protocol_id",
    "pair_type",
    "model_name",
    "seed",
    "seed_t1",
    "seed_t2",
    "seed_pair",
    "class_id",
    "config_id_t1",
    "config_id_t2",
    "run_id_t1",
    "run_id_t2",
]
RAW_COLUMNS = [
    "tko_at_5",
    "tko_at_10",
    "tko_at_20",
    "tko_at_30",
    "spearman_rho",
    "kendall_tau",
    "sign_stability",
    "w1_shift",
    "n_class_t1",
    "n_class_t2",
]
ATTRIBUTION_METHODS = {"shap", "integrated_gradients"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compare_columns(source: pd.DataFrame, target: pd.DataFrame, columns: list[str]) -> list[str]:
    issues: list[str] = []
    for column in columns:
        left = pd.to_numeric(source[column], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(target[column], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True):
            issues.append(f"raw stability column changed: {column}")
    return issues


def audit(source_root: Path, target_root: Path, config_path: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    target_root = target_root.resolve()
    config_path = config_path.resolve()
    experiment = read_yaml(config_path)
    metrics = read_yaml(Path(experiment["metrics_config"]))
    weights = np.asarray((metrics.get("edi", {}) or {})["weights"], dtype=float)
    scale_map = {
        str(key): float(value)
        for key, value in ((metrics.get("edi", {}) or {}).get("w1_ref95_frozen_by_dataset", {}) or {}).items()
    }
    issues: list[str] = []

    stage_path = target_root / "provenance" / "edi_recalibration_stage.json"
    if not stage_path.exists():
        issues.append("stage provenance is missing")
        stage: dict[str, Any] = {}
    else:
        stage = json.loads(stage_path.read_text(encoding="utf-8"))
        if Path(stage.get("source_root", "")).resolve() != source_root:
            issues.append("stage provenance source root mismatch")

    source_tables = source_root / "results" / "tables"
    target_tables = target_root / "results" / "tables"
    for name, expected_hash in (stage.get("source_table_sha256", {}) or {}).items():
        source_path = source_tables / name
        if not source_path.exists() or _sha256(source_path) != expected_hash:
            issues.append(f"upstream source table changed after staging: {name}")

    sanity_path = target_tables / "sanity_checks.csv"
    sanity_hash = stage.get("sanity_source_sha256")
    if sanity_hash:
        if not sanity_path.exists():
            issues.append("target sanity_checks.csv is missing")
        elif _sha256(sanity_path) != sanity_hash:
            issues.append("target sanity_checks.csv differs from the declared sanity source")

    source = pd.read_csv(source_tables / "stability_metrics.csv")
    target = pd.read_csv(target_tables / "stability_metrics.csv")
    if len(source) != len(target):
        issues.append(f"stability row count changed: {len(source)} -> {len(target)}")
    missing_identity = sorted(set(IDENTITY_COLUMNS).difference(source.columns).union(set(IDENTITY_COLUMNS).difference(target.columns)))
    if missing_identity:
        issues.append(f"stability identity columns missing: {missing_identity}")
        merged_source = source
        merged_target = target
    else:
        if source.duplicated(IDENTITY_COLUMNS).any() or target.duplicated(IDENTITY_COLUMNS).any():
            issues.append("stability identity is not unique")
        merged_source = source.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)
        merged_target = target.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)
        if not merged_source[IDENTITY_COLUMNS].equals(merged_target[IDENTITY_COLUMNS]):
            issues.append("stability row identity changed")
        else:
            issues.extend(_compare_columns(merged_source, merged_target, RAW_COLUMNS))

    attribution = target[target["method"].astype(str).isin(ATTRIBUTION_METHODS)].copy()
    observed_datasets = set(attribution["dataset_id"].astype(str))
    undeclared_datasets = sorted(observed_datasets.difference(scale_map))
    if undeclared_datasets:
        issues.append(
            f"no frozen W1 scale for observed datasets: {undeclared_datasets}"
        )
    active_scale_map = {
        dataset_id: scale_map[dataset_id]
        for dataset_id in sorted(observed_datasets.intersection(scale_map))
    }
    expected_edi = np.empty(len(attribution), dtype=float)
    for index, (_, row) in enumerate(attribution.iterrows()):
        dataset_id = str(row["dataset_id"])
        if dataset_id not in scale_map:
            issues.append(f"no frozen W1 scale for dataset={dataset_id!r}")
            expected_edi[index] = np.nan
            continue
        expected_edi[index] = (
            weights[0] * (1.0 - float(row["tko_at_10"]))
            + weights[1] * (1.0 - (float(row["spearman_rho"]) + 1.0) / 2.0)
            + weights[2] * (1.0 - float(row["sign_stability"]))
            + weights[3] * min(float(row["w1_shift"]) / scale_map[dataset_id], 1.0)
        )
    if not np.allclose(
        attribution["edi"].to_numpy(dtype=float),
        expected_edi,
        rtol=0.0,
        atol=1e-12,
        equal_nan=False,
    ):
        issues.append("target EDI does not reproduce the frozen-scale equation")

    calibration = pd.read_csv(target_tables / "w1_calibration.csv")
    for _, row in calibration.iterrows():
        dataset_id = str(row["dataset_id"])
        if dataset_id not in scale_map or not np.isclose(
            float(row["w1_ref95"]), scale_map.get(dataset_id, np.nan), rtol=0.0, atol=1e-12
        ):
            issues.append(f"calibration table scale mismatch for dataset={dataset_id!r}")

    sensitivity = pd.read_csv(target_tables / "edi_normalization_sensitivity.csv")
    q95 = sensitivity[sensitivity["normalization_id"].astype(str).eq("q95_clip")]
    q95_scales = q95.groupby("dataset_id")["reference_scale"].unique().to_dict()
    for dataset_id, scale in active_scale_map.items():
        values = np.asarray(q95_scales.get(dataset_id, []), dtype=float)
        if values.size != 1 or not np.isclose(values[0], scale, rtol=0.0, atol=1e-12):
            issues.append(f"q95 control scale mismatch for dataset={dataset_id!r}")

    if IDENTITY_COLUMNS and not q95.empty:
        q95_compare = attribution[IDENTITY_COLUMNS + ["edi"]].merge(
            q95[IDENTITY_COLUMNS + ["edi"]],
            on=IDENTITY_COLUMNS,
            how="outer",
            suffixes=("_primary", "_q95"),
            indicator=True,
        )
        if not q95_compare["_merge"].eq("both").all() or not np.allclose(
            q95_compare["edi_primary"], q95_compare["edi_q95"], rtol=0.0, atol=1e-12
        ):
            issues.append("q95 sensitivity rows do not exactly reproduce primary EDI")

    required_derived = {
        "bootstrap_ci.csv",
        "effect_sizes.csv",
        "stat_tests.csv",
        "regression_rq4.csv",
        "class_feature_edi_association.csv",
        "feature_category_edi_association.csv",
    }
    missing_derived = sorted(
        name for name in required_derived if not (target_tables / name).exists()
    )
    if missing_derived:
        issues.append(f"missing regenerated EDI-dependent tables: {missing_derived}")

    clipping = {
        dataset_id: float(
            (group["w1_shift"].to_numpy(dtype=float) >= active_scale_map[dataset_id]).mean()
        )
        for dataset_id, group in attribution.groupby("dataset_id")
        if dataset_id in active_scale_map
    }
    report = {
        "status": "failed" if issues else "passed",
        "issues": issues,
        "source_root": str(source_root),
        "target_root": str(target_root),
        "config": str(config_path),
        "source_stability_rows": int(len(source)),
        "target_stability_rows": int(len(target)),
        "attribution_rows": int(len(attribution)),
        "declared_frozen_scales": scale_map,
        "frozen_scales": active_scale_map,
        "fraction_clipped_by_dataset": clipping,
        "primary_q95_max_abs_edi_difference": float(
            np.max(np.abs(q95_compare["edi_primary"] - q95_compare["edi_q95"]))
        )
        if not q95.empty and not q95_compare.empty
        else None,
    }
    output = target_root / "provenance" / "edi_q95_recalibration_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if issues:
        raise RuntimeError("EDI q95 recalibration audit failed: " + "; ".join(issues))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit isolated EDI q95 recalibration")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source_root, args.target_root, args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
