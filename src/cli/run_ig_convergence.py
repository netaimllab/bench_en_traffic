from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.cli.run_explain import _cap_samples, _resolve_path, _sample_per_class
from src.common.config import ensure_dirs, read_yaml
from src.common.io import (
    build_feature_lookup,
    get_configured_feature_columns,
    join_manifest_with_features,
    read_table,
    write_table,
)
from src.explainers.integrated_gradients import (
    compute_integrated_gradients,
    integrated_gradients_completeness_error,
)


def _select_protocol_worst(runtime: pd.DataFrame) -> list[str]:
    """Select the largest 32-step completeness error in each protocol."""
    required = {"run_id", "protocol_id", "ig_max_completeness_error"}
    missing = sorted(required.difference(runtime.columns))
    if missing:
        raise ValueError(f"explainer_runtime.csv is missing columns: {missing}")

    frame = runtime.copy()
    frame["ig_max_completeness_error"] = pd.to_numeric(
        frame["ig_max_completeness_error"], errors="coerce"
    )
    frame = frame[np.isfinite(frame["ig_max_completeness_error"])].copy()
    if frame.empty:
        raise ValueError("No finite Integrated Gradients diagnostics are available")

    selected: list[str] = []
    for protocol_id in sorted(frame["protocol_id"].astype(str).unique()):
        group = frame[frame["protocol_id"].astype(str) == protocol_id]
        worst_index = group["ig_max_completeness_error"].idxmax()
        selected.append(str(group.loc[worst_index, "run_id"]))
    return selected


def _smallest_passing_step(
    results: pd.DataFrame,
    *,
    expected_run_ids: set[str],
) -> int | None:
    """Return the smallest step count meeting both completeness-error limits for every selected run."""
    if results.empty:
        return None
    for step in sorted(results["steps"].astype(int).unique()):
        at_step = results[results["steps"].astype(int) == step]
        observed = set(at_step["run_id"].astype(str))
        if observed != expected_run_ids:
            continue
        if at_step["mean_gate_pass"].astype(bool).all() and at_step[
            "max_gate_pass"
        ].astype(bool).all():
            return int(step)
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate test-role IG step convergence (not an audit of saved S2 training arrays)"
    )
    parser.add_argument("--config", required=True, help="Experiment YAML")
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=[32, 64, 128, 256],
        help="Integration-step counts to evaluate",
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=[],
        help="Run ID to evaluate; repeat for multiple runs. Defaults to the worst run per protocol.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional output directory; defaults below the experiment output root",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    steps = sorted(set(int(value) for value in args.steps))
    if not steps or min(steps) < 2:
        raise ValueError("Every Integrated Gradients step count must be at least two")

    experiment = read_yaml(args.config)
    dataset_cfg = read_yaml(experiment["dataset_config"])
    output_root = Path(experiment["output_root"]).resolve()
    explain_cfg = experiment.get("explain", {}) or {}
    gate_cfg = experiment.get("integrated_gradients_audit", {}) or {}
    max_mean_error = float(gate_cfg["max_mean_completeness_error"])
    max_single_error = float(gate_cfg["max_single_completeness_error"])
    max_repeatability = float(gate_cfg["max_repeatability_abs_difference"])
    n_repeatability = int(gate_cfg["min_repeatability_samples"])

    runtime_path = output_root / "results" / "tables" / "explainer_runtime.csv"
    predictive_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    runtime = read_table(runtime_path)
    predictive = read_table(predictive_path)
    selected_run_ids = (
        [str(value) for value in args.run_id]
        if args.run_id
        else _select_protocol_worst(runtime)
    )
    if len(selected_run_ids) != len(set(selected_run_ids)):
        raise ValueError("Duplicate --run-id values are not allowed")

    predictive = predictive[
        predictive["run_id"].astype(str).isin(selected_run_ids)
    ].copy()
    observed_run_ids = set(predictive["run_id"].astype(str))
    expected_run_ids = set(selected_run_ids)
    if observed_run_ids != expected_run_ids:
        missing = sorted(expected_run_ids.difference(observed_run_ids))
        raise ValueError(f"Selected run IDs are absent from predictive metrics: {missing}")

    id_col = dataset_cfg.get("id_col", "sample_id")
    label_col = dataset_cfg.get("label_col", "label")
    feature_df = read_table(dataset_cfg["feature_path"])
    feature_cols = get_configured_feature_columns(feature_df, dataset_cfg)
    feature_view = build_feature_lookup(
        feature_df, id_col=id_col, feature_cols=feature_cols
    )

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else output_root / "results" / "diagnostics" / "ig_convergence"
    )
    ensure_dirs(output_dir)
    n_per_class = int(explain_cfg.get("n_per_class", 100))
    background_max_samples = int(explain_cfg.get("background_max_samples", 20000))
    batch_size = int(explain_cfg.get("integrated_gradients_batch_size", 256))

    result_rows: list[dict[str, Any]] = []
    sample_checks: list[dict[str, Any]] = []
    started = datetime.now(timezone.utc).isoformat()

    for _, run in predictive.sort_values("run_id").iterrows():
        run_id = str(run["run_id"])
        seed = int(run["seed"])
        protocol_id = str(run["protocol_id"])
        manifest_path = _resolve_path(output_root, str(run["manifest"]))
        explanation_manifest_path = manifest_path.with_suffix(".explain.parquet")
        if not explanation_manifest_path.exists():
            raise FileNotFoundError(
                f"Required explanation manifest is missing: {explanation_manifest_path}"
            )

        model_path = output_root / "artifacts" / "models" / f"{run_id}.joblib"
        preproc_path = output_root / "artifacts" / "preproc" / f"{run_id}.joblib"
        checkpoint_dir = (
            output_root / "results" / "checkpoints" / "explanations" / run_id
        )
        for required in (model_path, preproc_path, checkpoint_dir / "local_ig_meta.csv"):
            if not required.exists():
                raise FileNotFoundError(f"Required convergence input is missing: {required}")

        model = joblib.load(model_path)
        preproc = joblib.load(preproc_path)
        manifest = read_table(manifest_path)
        merged = join_manifest_with_features(
            manifest,
            feature_view,
            manifest_id_col="sample_id",
            feature_id_col=id_col,
        )
        train_df = merged[merged["role"] == "train"].copy()
        attribution_manifest = read_table(explanation_manifest_path)
        attribution_merged = join_manifest_with_features(
            attribution_manifest,
            feature_view,
            manifest_id_col="sample_id",
            feature_id_col=id_col,
        )
        attribution_test_df = attribution_merged[
            attribution_merged["role"] == "test"
        ].copy()
        sampled = _sample_per_class(
            attribution_test_df,
            label_col=label_col,
            n_per_class=n_per_class,
            seed=seed,
        )
        stored_meta = read_table(checkpoint_dir / "local_ig_meta.csv")
        sampled_ids = sampled["sample_id"].astype(str).tolist()
        stored_ids = stored_meta["sample_id"].astype(str).tolist()
        sample_ids_match = sampled_ids == stored_ids
        if not sample_ids_match:
            raise RuntimeError(
                f"Reconstructed attribution sample differs from stored metadata for {run_id}"
            )

        train_bg_df = _cap_samples(
            train_df,
            label_col=label_col,
            max_samples=background_max_samples,
            seed=seed,
        )
        x_background = preproc.transform(train_bg_df[feature_cols])
        x_sample = preproc.transform(sampled[feature_cols])
        target_indices = model.predict_class_indices(x_sample)
        sample_checks.append(
            {
                "run_id": run_id,
                "protocol_id": protocol_id,
                "seed": seed,
                "n_sampled": len(sampled),
                "n_background": len(train_bg_df),
                "n_features": len(feature_cols),
                "sample_ids_match": sample_ids_match,
            }
        )

        previous: np.ndarray | None = None
        for step in steps:
            began = time.perf_counter()
            attributions = compute_integrated_gradients(
                model,
                x_sample,
                background=x_background,
                target_indices=target_indices,
                steps=step,
                batch_size=batch_size,
            )
            elapsed = time.perf_counter() - began
            errors = integrated_gradients_completeness_error(
                model,
                x_sample,
                attributions,
                background=x_background,
                target_indices=target_indices,
            )
            repeated = compute_integrated_gradients(
                model,
                x_sample[:n_repeatability],
                background=x_background,
                target_indices=target_indices[:n_repeatability],
                steps=step,
                batch_size=batch_size,
            )
            repeatability_difference = float(
                np.max(np.abs(repeated - attributions[:n_repeatability]))
            )
            if previous is None:
                mean_delta = float("nan")
                max_delta = float("nan")
            else:
                delta = np.abs(attributions - previous)
                mean_delta = float(np.mean(delta))
                max_delta = float(np.max(delta))
            mean_error = float(np.mean(errors))
            maximum_error = float(np.max(errors))
            result_rows.append(
                {
                    "run_id": run_id,
                    "protocol_id": protocol_id,
                    "config_id": str(run["config_id"]),
                    "seed": seed,
                    "steps": step,
                    "n_sampled": len(x_sample),
                    "mean_completeness_error": mean_error,
                    "median_completeness_error": float(np.median(errors)),
                    "p95_completeness_error": float(np.quantile(errors, 0.95)),
                    "p99_completeness_error": float(np.quantile(errors, 0.99)),
                    "max_completeness_error": maximum_error,
                    "mean_gate_pass": mean_error <= max_mean_error,
                    "max_gate_pass": maximum_error <= max_single_error,
                    "repeatability_max_abs_difference": repeatability_difference,
                    "repeatability_gate_pass": repeatability_difference
                    <= max_repeatability,
                    "mean_abs_delta_from_previous_step": mean_delta,
                    "max_abs_delta_from_previous_step": max_delta,
                    "elapsed_seconds": elapsed,
                }
            )
            print(
                json.dumps(
                    {
                        "event": "ig_convergence_step",
                        "run_id": run_id,
                        "protocol_id": protocol_id,
                        "steps": step,
                        "mean_completeness_error": mean_error,
                        "max_completeness_error": maximum_error,
                        "mean_gate_pass": mean_error <= max_mean_error,
                        "max_gate_pass": maximum_error <= max_single_error,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            previous = attributions

    results = pd.DataFrame(result_rows).sort_values(["steps", "protocol_id"])
    checks = pd.DataFrame(sample_checks).sort_values(["protocol_id", "run_id"])
    write_table(results, output_dir / "ig_convergence.csv")
    write_table(checks, output_dir / "ig_convergence_sample_checks.csv")
    selected_step = _smallest_passing_step(
        results, expected_run_ids=expected_run_ids
    )
    summary = {
        "status": "passed" if selected_step is not None else "no_candidate_passed",
        "attribution_role_scope": "test_only",
        "saved_training_arrays_checked": False,
        "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(args.config).resolve()),
        "output_root": str(output_root),
        "selected_run_ids": selected_run_ids,
        "selection_rule": "explicit" if args.run_id else "worst_32_step_run_per_protocol",
        "evaluated_steps": steps,
        "selected_steps": selected_step,
        "gates": {
            "max_mean_completeness_error": max_mean_error,
            "max_single_completeness_error": max_single_error,
            "max_repeatability_abs_difference": max_repeatability,
            "repeatability_samples": n_repeatability,
        },
        "sample_identity_passed": bool(checks["sample_ids_match"].all()),
        "n_selected_runs": len(selected_run_ids),
    }
    (output_dir / "ig_convergence_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
