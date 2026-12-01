from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import read_yaml


ATTRIBUTION_METHODS = {"shap", "integrated_gradients"}
PATH_COLUMNS = {"manifest", "explanation_manifest"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _rewrite_source_paths(path: Path, source_root: Path, target_root: Path) -> None:
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return
    changed = False
    for column in PATH_COLUMNS.intersection(frame.columns):
        values = frame[column].astype("string")
        rewritten = values.str.replace(
            str(source_root), str(target_root), regex=False
        )
        if not rewritten.equals(values):
            frame[column] = rewritten
            changed = True
    if changed:
        frame.to_csv(path, index=False)


def _declared_reference(experiment: dict[str, Any], metrics: dict[str, Any]) -> tuple[str, list[str], float]:
    dataset_key = str(experiment["dataset_key"])
    dataset_aliases = {"tls": "tls_year22", "quicext": "quicext25", "quic": "quic22"}
    dataset_id = dataset_aliases.get(dataset_key, dataset_key)
    edi = metrics.get("edi", {}) or {}
    config_ids = list((edi.get("w1_reference_config_ids_by_dataset", {}) or {}).get(dataset_id, []))
    scales = edi.get("w1_ref95_frozen_by_dataset", {}) or {}
    if not config_ids or dataset_id not in scales:
        raise ValueError(f"Missing frozen W1 calibration declaration for {dataset_id}")
    return dataset_id, [str(value) for value in config_ids], float(scales[dataset_id])


def _calibration_q95(
    calibration_root: Path,
    *,
    dataset_id: str,
    config_ids: list[str],
    quantile: float,
) -> tuple[float, int]:
    stability = pd.read_csv(calibration_root / "results" / "tables" / "stability_metrics.csv")
    reference = stability[
        stability["dataset_id"].astype(str).eq(dataset_id)
        & stability["method"].astype(str).isin(ATTRIBUTION_METHODS)
        & stability["protocol_id"].astype(str).eq("S1_in_time")
        & stability["pair_type"].astype(str).eq("within_period_cross_seed")
        & stability["config_id_t1"].astype(str).isin(config_ids)
        & stability["config_id_t2"].astype(str).isin(config_ids)
    ]
    values = pd.to_numeric(reference["w1_shift"], errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        raise RuntimeError("Declared S1-primary W1 calibration rows are absent")
    return float(np.quantile(values, quantile)), int(values.size)


def stage(
    source_root: Path,
    config_path: Path,
    calibration_root: Path | None = None,
    sanity_root: Path | None = None,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    config_path = config_path.resolve()
    experiment = read_yaml(config_path)
    metrics_path = Path(experiment["metrics_config"]).resolve()
    metrics = read_yaml(metrics_path)
    target_root = Path(experiment["output_root"]).resolve()
    calibration_root = (calibration_root or source_root).resolve()
    sanity_root = (sanity_root or source_root).resolve()
    sanity_enabled = bool(experiment.get("sanity", {}) or {}) and _as_bool(
        (experiment.get("pipeline", {}) or {}).get("run_sanity", True)
    )

    if source_root == target_root:
        raise ValueError("Source and target output roots must differ")
    if target_root.exists() and any(target_root.iterdir()):
        raise FileExistsError(f"Target root is not empty: {target_root}")
    source_tables = source_root / "results" / "tables"
    source_explanations = source_root / "results" / "checkpoints" / "explanations"
    source_splits = source_root / "splits"
    for required in (source_tables, source_explanations, source_splits):
        if not required.exists():
            raise FileNotFoundError(required)

    dataset_id, config_ids, frozen_scale = _declared_reference(experiment, metrics)
    quantile = float((metrics.get("edi", {}) or {}).get("w1_reference_quantile", 0.95))
    observed_scale, n_reference_rows = _calibration_q95(
        calibration_root,
        dataset_id=dataset_id,
        config_ids=config_ids,
        quantile=quantile,
    )
    if not np.isclose(observed_scale, frozen_scale, rtol=0.0, atol=1e-12):
        raise RuntimeError(
            f"Frozen W1 scale {frozen_scale:.17g} does not match calibration "
            f"q{quantile:g} {observed_scale:.17g}"
        )

    target_tables = target_root / "results" / "tables"
    target_tables.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_tables, target_tables)
    sanity_source = sanity_root / "results" / "tables" / "sanity_checks.csv"
    if sanity_enabled:
        if not sanity_source.exists():
            raise FileNotFoundError(sanity_source)
        shutil.copy2(sanity_source, target_tables / "sanity_checks.csv")
    checkpoints = target_root / "results" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    os.symlink(source_explanations, checkpoints / "explanations", target_is_directory=True)
    os.symlink(source_splits, target_root / "splits", target_is_directory=True)
    for table in target_tables.glob("*.csv"):
        _rewrite_source_paths(table, source_root, target_root)

    provenance = target_root / "provenance"
    upstream = provenance / "upstream_source"
    upstream.mkdir(parents=True, exist_ok=True)
    source_provenance = source_root / "provenance"
    copied_provenance: list[str] = []
    for pattern in (
        "source_config_fingerprint.sha256",
        "run_status*.txt",
        "frozen_artifacts*.sha256",
        "frozen_artifacts*.json",
        "*audit*.json",
        "*review*.json",
    ):
        for path in sorted(source_provenance.glob(pattern)):
            destination = upstream / path.name
            shutil.copy2(path, destination)
            copied_provenance.append(path.name)

    sanity_provenance = sanity_root / "provenance"
    copied_sanity_provenance: list[str] = []
    if sanity_enabled and sanity_root != source_root and sanity_provenance.exists():
        upstream_sanity = provenance / "upstream_sanity"
        upstream_sanity.mkdir(parents=True, exist_ok=True)
        for pattern in ("run_status*.txt", "sanity_audit.json", "source_config_fingerprint.sha256"):
            for path in sorted(sanity_provenance.glob(pattern)):
                destination = upstream_sanity / path.name
                shutil.copy2(path, destination)
                copied_sanity_provenance.append(path.name)

    source_hashes = {
        path.name: _sha256(path) for path in sorted(source_tables.glob("*.csv"))
    }
    report = {
        "status": "passed",
        "source_root": str(source_root),
        "target_root": str(target_root),
        "calibration_root": str(calibration_root),
        "sanity_root": str(sanity_root),
        "sanity_enabled": sanity_enabled,
        "sanity_source_sha256": _sha256(sanity_source) if sanity_enabled else None,
        "dataset_id": dataset_id,
        "reference_config_ids": config_ids,
        "reference_quantile": quantile,
        "reference_rows": n_reference_rows,
        "observed_reference_scale": observed_scale,
        "frozen_reference_scale": frozen_scale,
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "metrics_config": str(metrics_path),
        "metrics_config_sha256": _sha256(metrics_path),
        "source_table_sha256": source_hashes,
        "copied_provenance": sorted(set(copied_provenance)),
        "copied_sanity_provenance": sorted(set(copied_sanity_provenance)),
        "reuse_policy": (
            "Upstream splits and explanation checkpoints are read-only symlinks; "
            "tables are copied before EDI-dependent outputs are regenerated."
        ),
    }
    (provenance / "edi_recalibration_stage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage an isolated EDI recalibration root")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--calibration-root", type=Path)
    parser.add_argument("--sanity-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            stage(
                args.source_root,
                args.config,
                args.calibration_root,
                args.sanity_root,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
