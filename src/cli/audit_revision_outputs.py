from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import read_yaml
from src.cli.run_sanity import (
    SANITY_KEY_COLUMNS,
    SANITY_METRICS,
    SANITY_RANDOMIZATION_TYPES,
    _complete_sanity_run_ids,
    _pick_run_subset,
)


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required revision artifact is missing: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Required revision artifact is empty: {path}")
    return frame


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _audit_sanity_checks(
    *,
    output_root: Path,
    predictive: pd.DataFrame,
    experiment: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    sanity_cfg = experiment.get("sanity", {}) or {}
    pipeline_cfg = experiment.get("pipeline", {}) or {}
    if not sanity_cfg or not _as_bool(pipeline_cfg.get("run_sanity", True)):
        return None, []

    issues: list[str] = []
    required_predictive_columns = {
        "run_id",
        "model_name",
        "protocol_id",
        "config_id",
        "seed",
    }
    missing_predictive_columns = sorted(
        required_predictive_columns.difference(predictive.columns)
    )
    if missing_predictive_columns:
        return None, [
            "predictive_metrics cannot define sanity coverage because columns are "
            f"missing: {missing_predictive_columns}"
        ]

    candidates = predictive.copy()
    sanity_seed_list = {
        int(value) for value in sanity_cfg.get("seed_list", [])
    }
    if sanity_seed_list:
        candidates = candidates[
            candidates["seed"].astype(int).isin(sanity_seed_list)
        ].copy()
    representative_config_ids = {
        str(value) for value in sanity_cfg.get("representative_config_ids", [])
    }
    if representative_config_ids:
        candidates = candidates[
            candidates["config_id"].astype(str).isin(representative_config_ids)
        ].copy()
    sanity_model_names = {
        str(value) for value in sanity_cfg.get("model_names", [])
    }
    if sanity_model_names:
        candidates = candidates[
            candidates["model_name"].astype(str).isin(sanity_model_names)
        ].copy()

    max_runs_raw = sanity_cfg.get("max_runs")
    max_runs = int(max_runs_raw) if max_runs_raw is not None else None
    selected = _pick_run_subset(candidates, max_runs=max_runs)
    expected_run_ids = set(selected["run_id"].astype(str))
    if not expected_run_ids:
        return None, ["sanity configuration selects no predictive runs"]

    sanity_path = output_root / "results" / "tables" / "sanity_checks.csv"
    if not sanity_path.exists():
        return {
            "expected_runs": len(expected_run_ids),
            "observed_runs": 0,
            "complete_runs": 0,
            "coverage": [],
        }, ["sanity_checks.csv is missing"]

    sanity = pd.read_csv(sanity_path)
    required_columns = set(SANITY_KEY_COLUMNS) | {
        "model_name",
        "protocol_id",
        "config_id",
        "seed",
        "value",
    }
    missing_columns = sorted(required_columns.difference(sanity.columns))
    if missing_columns:
        return {
            "expected_runs": len(expected_run_ids),
            "observed_runs": int(sanity.get("run_id", pd.Series(dtype=str)).nunique()),
            "complete_runs": 0,
            "coverage": [],
        }, [f"sanity_checks.csv is missing columns: {missing_columns}"]

    observed_run_ids = set(sanity["run_id"].astype(str))
    complete_run_ids = _complete_sanity_run_ids(sanity)
    missing_run_ids = sorted(expected_run_ids.difference(complete_run_ids))
    unexpected_run_ids = sorted(observed_run_ids.difference(expected_run_ids))
    if missing_run_ids:
        issues.append(
            f"sanity checks are incomplete for selected runs: {missing_run_ids[:5]}"
        )
    if unexpected_run_ids:
        issues.append(
            f"sanity checks contain unselected runs: {unexpected_run_ids[:5]}"
        )
    if sanity.duplicated(SANITY_KEY_COLUMNS).any():
        issues.append("sanity_checks contains duplicate metric cells")

    values = pd.to_numeric(sanity["value"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        issues.append("sanity_checks contains non-finite metric values")

    expected_cells = (
        len(expected_run_ids)
        * len(SANITY_RANDOMIZATION_TYPES)
        * len(SANITY_METRICS)
    )
    if len(sanity) != expected_cells:
        issues.append(
            f"sanity metric row count {len(sanity)} != expected {expected_cells}"
        )

    coverage = (
        sanity.drop_duplicates("run_id")
        .groupby(["model_name", "protocol_id"], dropna=False)
        .size()
        .rename("n_runs")
        .reset_index()
        .sort_values(["model_name", "protocol_id"], kind="stable")
        .to_dict(orient="records")
    )
    report = {
        "expected_runs": len(expected_run_ids),
        "observed_runs": len(observed_run_ids),
        "complete_runs": len(complete_run_ids),
        "expected_metric_rows": expected_cells,
        "observed_metric_rows": len(sanity),
        "coverage": coverage,
        "representative_config_ids": sorted(representative_config_ids),
        "seed_list": sorted(sanity_seed_list),
    }
    return report, issues


def _audit_integrated_gradients(
    *,
    output_root: Path,
    predictive: pd.DataFrame,
    experiment: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Audit every used attribution role; legacy runtime diagnostics are test-only."""
    from src.explainers.ig_audit import validate_roles
    issues: list[str] = []
    gate_cfg = experiment.get("integrated_gradients_audit", {}) or {}
    required_gates = {
        "max_mean_completeness_error",
        "max_single_completeness_error",
        "max_repeatability_abs_difference",
        "min_repeatability_samples",
        "min_sampled_class_coverage",
    }
    missing_gates = sorted(required_gates.difference(gate_cfg))
    if missing_gates:
        return None, [f"Integrated Gradients audit gates are missing: {missing_gates}"]

    runtime_path = output_root / "results" / "tables" / "explainer_runtime.csv"
    if not runtime_path.exists():
        return None, ["Integrated Gradients runtime artifact is missing"]
    runtime = pd.read_csv(runtime_path)
    required_runtime_columns = {
        "run_id",
        "model_family",
        "protocol_id",
        "n_sampled",
        "integrated_gradients_enabled",
        "attribution_method",
        "ig_steps",
        "ig_mean_completeness_error",
        "ig_max_completeness_error",
        "ig_repeatability_n_samples",
        "ig_repeatability_max_abs_difference",
    }
    missing_runtime_columns = sorted(required_runtime_columns.difference(runtime))
    if missing_runtime_columns:
        return None, [
            f"Integrated Gradients runtime artifact is missing columns: {missing_runtime_columns}"
        ]

    expected_run_ids = set(predictive["run_id"].astype(str))
    runtime = runtime[runtime["run_id"].astype(str).isin(expected_run_ids)].copy()
    if runtime.empty:
        return None, ["Integrated Gradients runtime contains no expected runs"]
    observed_run_ids = set(runtime["run_id"].astype(str))
    if runtime["run_id"].duplicated().any():
        issues.append("Integrated Gradients runtime contains duplicate runs")
    if observed_run_ids != expected_run_ids:
        issues.append("Integrated Gradients runtime run set differs from predictive runs")
    if not runtime["model_family"].astype(str).eq("mlp").all():
        issues.append("Integrated Gradients runtime contains a non-MLP model family")
    if not runtime["attribution_method"].astype(str).eq("integrated_gradients").all():
        issues.append("Integrated Gradients runtime has an incorrect attribution method")
    if not runtime["integrated_gradients_enabled"].map(_as_bool).all():
        issues.append("Integrated Gradients is disabled for one or more neural runs")

    explain_cfg = experiment.get("explain", {}) or {}
    configured_steps = int(explain_cfg.get("integrated_gradients_steps", 0))
    if configured_steps < 2 or not runtime["ig_steps"].astype(int).eq(configured_steps).all():
        issues.append("Integrated Gradients step count differs from the configured value")

    numeric_columns = [
        "ig_mean_completeness_error",
        "ig_max_completeness_error",
        "ig_repeatability_n_samples",
        "ig_repeatability_max_abs_difference",
    ]
    numeric = runtime[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        issues.append("Integrated Gradients diagnostics contain non-finite values")

    max_mean_error = float(runtime["ig_mean_completeness_error"].max())
    max_single_error = float(runtime["ig_max_completeness_error"].max())
    max_repeatability_difference = float(
        runtime["ig_repeatability_max_abs_difference"].max()
    )
    min_repeatability_samples = int(runtime["ig_repeatability_n_samples"].min())
    if max_mean_error > float(gate_cfg["max_mean_completeness_error"]):
        issues.append("Integrated Gradients mean completeness-error gate failed")
    if max_single_error > float(gate_cfg["max_single_completeness_error"]):
        issues.append("Integrated Gradients maximum completeness-error gate failed")
    if max_repeatability_difference > float(
        gate_cfg["max_repeatability_abs_difference"]
    ):
        issues.append("Integrated Gradients repeatability gate failed")
    if min_repeatability_samples < int(gate_cfg["min_repeatability_samples"]):
        issues.append("Integrated Gradients repeatability sample-count gate failed")

    dataset_cfg = read_yaml(experiment["dataset_config"])
    expected_features = len(dataset_cfg.get("feature_policy", {}).get("include", []))
    expected_classes = int(dataset_cfg.get("label_policy", {}).get("expected_classes", 0))
    minimum_coverage = float(gate_cfg["min_sampled_class_coverage"])
    observed_coverages: list[float] = []
    checkpoint_root = output_root / "results" / "checkpoints" / "explanations"
    for _, runtime_row in runtime.iterrows():
        run_id = str(runtime_row["run_id"])
        run_dir = checkpoint_root / run_id
        role_path = run_dir / "ig_role_diagnostics.json"
        if not role_path.exists():
            issues.append(f"Integrated Gradients role numerical diagnostics are missing: {run_id}")
        else:
            try:
                role_report = json.loads(role_path.read_text())
                issues.extend(validate_roles(
                    role_report, run_id=run_id, protocol=str(runtime_row["protocol_id"]),
                    directory=run_dir, gates=gate_cfg, steps=configured_steps,
                ))
            except (ValueError, TypeError, AttributeError) as exc:
                issues.append(f"Invalid Integrated Gradients role diagnostics: {run_id}: {exc}")
        required_files = [
            run_dir / "local_ig.npy",
            run_dir / "local_ig_meta.csv",
            run_dir / "global_ig_abs.csv",
            run_dir / "global_ig_signed.csv",
        ]
        if str(runtime_row["protocol_id"]) == "S2_forward_time":
            required_files.extend(
                [
                    run_dir / "local_ig_train.npy",
                    run_dir / "local_ig_meta_train.csv",
                    run_dir / "global_ig_abs_train.csv",
                    run_dir / "global_ig_signed_train.csv",
                ]
            )
        missing_files = [str(path) for path in required_files if not path.exists()]
        if missing_files:
            issues.append(f"Integrated Gradients artifacts are missing for {run_id}")
            continue

        for suffix in ("", "_train"):
            if suffix and str(runtime_row["protocol_id"]) != "S2_forward_time":
                continue
            local = np.load(run_dir / f"local_ig{suffix}.npy", mmap_mode="r")
            meta = pd.read_csv(run_dir / f"local_ig_meta{suffix}.csv")
            if local.ndim != 2 or local.shape[0] != len(meta):
                issues.append(f"Integrated Gradients row shape is invalid for {run_id}{suffix}")
                continue
            if expected_features > 0 and local.shape[1] != expected_features:
                issues.append(
                    f"Integrated Gradients feature count is invalid for {run_id}{suffix}"
                )
            if not np.isfinite(local).all():
                issues.append(f"Integrated Gradients contains non-finite values for {run_id}{suffix}")
            if suffix == "" and len(meta) != int(runtime_row["n_sampled"]):
                issues.append(f"Integrated Gradients sampled-row count differs for {run_id}")
            coverage = (
                meta["label"].nunique() / expected_classes if expected_classes > 0 else 1.0
            )
            observed_coverages.append(float(coverage))
            if coverage < minimum_coverage:
                issues.append(
                    f"Integrated Gradients sampled-class coverage is below the gate for "
                    f"{run_id}{suffix}: {coverage:.3f} < {minimum_coverage:.3f}"
                )

    report = {
        "n_runs": int(len(runtime)),
        "required_attribution_roles": int(len(runtime) + runtime["protocol_id"].eq("S2_forward_time").sum()),
        "runtime_diagnostic_scope": "test_only; all roles checked via hash-bound sidecars",
        "configured_steps": configured_steps,
        "max_observed_mean_completeness_error": max_mean_error,
        "max_observed_single_completeness_error": max_single_error,
        "max_observed_repeatability_abs_difference": max_repeatability_difference,
        "min_repeatability_samples": min_repeatability_samples,
        "minimum_sampled_class_coverage": (
            min(observed_coverages) if observed_coverages else None
        ),
        "gates": {key: gate_cfg[key] for key in sorted(required_gates)},
    }
    return report, issues


def audit_outputs(config_path: str | Path) -> dict[str, Any]:
    config = Path(config_path).resolve()
    experiment = read_yaml(config)
    output_root = Path(experiment["output_root"]).resolve()
    tables = output_root / "results" / "tables"
    split_summary = _read_required(tables / "split_summary.csv")
    predictive = _read_required(tables / "predictive_metrics.csv")
    stability = _read_required(tables / "stability_metrics.csv")

    model_ids = []
    for model_config in experiment.get("model_configs", []):
        model = read_yaml(model_config)
        model_ids.append(str(model.get("model_id", model["model_name"])))
    expected_runs = int(len(split_summary) * len(model_ids))
    issues: list[str] = []
    if predictive["run_id"].nunique() != expected_runs:
        issues.append(
            f"classifier run count {predictive['run_id'].nunique()} != expected {expected_runs}"
        )
    if predictive["run_id"].duplicated().any():
        issues.append("predictive_metrics contains duplicate run_id values")

    sanity_report, sanity_issues = _audit_sanity_checks(
        output_root=output_root,
        predictive=predictive,
        experiment=experiment,
    )
    issues.extend(sanity_issues)

    explanation_manifest_n_per_class = int(
        experiment.get("explanation_manifest_n_per_class", 0)
    )
    explanation_manifest_report: dict[str, Any] | None = None
    if explanation_manifest_n_per_class > 0:
        missing_sidecars: list[str] = []
        invalid_sidecars: list[str] = []
        sidecar_paths: set[Path] = set()
        for value in predictive["manifest"].dropna().astype(str).unique():
            manifest_path = Path(value)
            if not manifest_path.is_absolute():
                manifest_path = (output_root / manifest_path).resolve()
            sidecar = manifest_path.with_suffix(".explain.parquet")
            sidecar_paths.add(sidecar)
            if not sidecar.exists():
                missing_sidecars.append(str(sidecar))
                continue
            frame = pd.read_parquet(sidecar)
            if (
                frame.empty
                or set(frame.get("role", pd.Series(dtype=str)).astype(str))
                != {"train", "val", "test"}
                or frame["sample_id"].duplicated().any()
            ):
                invalid_sidecars.append(str(sidecar))
        if missing_sidecars:
            issues.append(
                f"missing explanation manifests: {missing_sidecars[:3]}"
            )
        if invalid_sidecars:
            issues.append(
                f"invalid explanation manifests: {invalid_sidecars[:3]}"
            )
        explanation_manifest_report = {
            "configured_n_per_class": explanation_manifest_n_per_class,
            "n_sidecars": len(sidecar_paths),
            "n_missing": len(missing_sidecars),
            "n_invalid": len(invalid_sidecars),
        }

    s1 = stability[stability["protocol_id"].astype(str) == "S1_in_time"].copy()
    if s1.empty:
        issues.append("no S1 stability rows")
    else:
        if set(s1["pair_type"].astype(str)) != {"within_period_cross_seed"}:
            issues.append("S1 contains a pair type other than within_period_cross_seed")
        if (s1["seed_t1"].astype(int) == s1["seed_t2"].astype(int)).any():
            issues.append("S1 contains same-seed comparisons")
        if (s1["config_id_t1"].astype(str) != s1["config_id_t2"].astype(str)).any():
            issues.append("S1 contains cross-period/config comparisons")

    families = set(predictive.get("model_family", predictive["model_name"]).astype(str))
    expected_method = "integrated_gradients" if families == {"mlp"} else "shap"
    if expected_method not in set(stability["method"].astype(str)):
        issues.append(f"expected attribution method {expected_method!r} is absent")
    integrated_gradients_report: dict[str, Any] | None = None
    if families == {"mlp"}:
        integrated_gradients_report, integrated_gradients_issues = (
            _audit_integrated_gradients(
                output_root=output_root,
                predictive=predictive,
                experiment=experiment,
            )
        )
        issues.extend(integrated_gradients_issues)

    calibration = _read_required(tables / "w1_calibration.csv")
    if not calibration["reference_pair_type"].astype(str).eq(
        "within_period_cross_seed"
    ).all():
        issues.append("W1 calibration includes non-baseline pair types")
    if (calibration["n_reference_rows"].astype(int) <= 0).any():
        issues.append("W1 calibration has no reference rows")

    sensitivity = _read_required(tables / "edi_normalization_sensitivity.csv")
    required_normalizations = {
        "q90_clip",
        "q95_clip",
        "q99_clip",
        "calibration_minmax",
        "calibration_ecdf",
        "without_w1",
    }
    missing_normalizations = sorted(
        required_normalizations.difference(sensitivity["normalization_id"].astype(str))
    )
    if missing_normalizations:
        issues.append(f"missing EDI normalization controls: {missing_normalizations}")

    calibration_scale_columns = {"dataset_id", "w1_ref95"}
    sensitivity_scale_columns = {
        "dataset_id",
        "normalization_id",
        "reference_scale",
    }
    stability_scale_columns = {"dataset_id", "method", "w1_ref95"}
    if not calibration_scale_columns.issubset(calibration.columns):
        issues.append(
            "W1 calibration is missing dataset_id/w1_ref95 scale columns"
        )
    elif not sensitivity_scale_columns.issubset(sensitivity.columns):
        issues.append(
            "EDI normalization sensitivity is missing q95 scale provenance columns"
        )
    elif not stability_scale_columns.issubset(stability.columns):
        issues.append("stability metrics are missing W1 scale provenance columns")
    else:
        attribution_methods = {"shap", "integrated_gradients"}
        attribution_rows = stability[
            stability["method"].astype(str).isin(attribution_methods)
        ]
        for _, calibration_row in calibration.iterrows():
            dataset_id = str(calibration_row["dataset_id"])
            primary_scale = float(calibration_row["w1_ref95"])
            q95_scales = pd.to_numeric(
                sensitivity.loc[
                    sensitivity["dataset_id"].astype(str).eq(dataset_id)
                    & sensitivity["normalization_id"].astype(str).eq("q95_clip"),
                    "reference_scale",
                ],
                errors="coerce",
            ).dropna()
            if q95_scales.empty or not np.allclose(
                q95_scales.to_numpy(dtype=float),
                primary_scale,
                rtol=0.0,
                atol=1e-12,
            ):
                issues.append(
                    f"q95 normalization control does not reproduce primary W1 scale "
                    f"for dataset={dataset_id!r}"
                )
            primary_row_scales = pd.to_numeric(
                attribution_rows.loc[
                    attribution_rows["dataset_id"].astype(str).eq(dataset_id),
                    "w1_ref95",
                ],
                errors="coerce",
            ).dropna()
            if primary_row_scales.empty or not np.allclose(
                primary_row_scales.to_numpy(dtype=float),
                primary_scale,
                rtol=0.0,
                atol=1e-12,
            ):
                issues.append(
                    f"primary stability rows disagree with calibrated W1 scale "
                    f"for dataset={dataset_id!r}"
                )

    coverage = _read_required(tables / "explainer_coverage_audit.csv")
    if families != {"mlp"} and "permutation" not in set(coverage["method"].astype(str)):
        issues.append("Permutation Importance coverage is absent")

    coverage_required = {
        "dataset_id",
        "protocol_id",
        "method",
        "n_run_pairs",
        "n_matched_run_pairs",
        "coverage_status",
        "cross_method_comparison_eligible",
    }
    missing_coverage_columns = sorted(coverage_required.difference(coverage.columns))
    support_report: list[dict[str, Any]] = []
    if missing_coverage_columns:
        issues.append(
            f"explainer coverage audit is missing columns: {missing_coverage_columns}"
        )
    else:
        for (dataset_id, protocol_id), group in coverage.groupby(
            ["dataset_id", "protocol_id"], dropna=False
        ):
            methods = set(group["method"].astype(str))
            pair_counts = {
                str(row["method"]): int(row["n_run_pairs"])
                for _, row in group.iterrows()
            }
            matched_values = set(group["n_matched_run_pairs"].astype(int))
            if len(matched_values) != 1:
                issues.append(
                    f"matched support count differs by method for {dataset_id}/{protocol_id}"
                )
            matched_count = max(matched_values) if matched_values else 0
            statuses = set(group["coverage_status"].astype(str))
            eligibility = {
                _as_bool(value)
                for value in group["cross_method_comparison_eligible"].tolist()
            }
            shap_count = int(pair_counts.get("shap", 0))
            permutation_count = int(pair_counts.get("permutation", 0))
            exact_match = (
                shap_count > 0
                and shap_count == permutation_count == int(matched_count)
            )
            if methods == {"shap"}:
                expected_status = "shap_only"
            elif methods == {"permutation"}:
                expected_status = "permutation_only"
            elif methods == {"integrated_gradients"}:
                expected_status = "integrated_gradients_only"
            elif methods == {"shap", "permutation"}:
                expected_status = "exact_match" if exact_match else "partial_overlap"
            else:
                expected_status = "methods_not_comparable"
            if statuses != {expected_status}:
                issues.append(
                    f"incorrect coverage status for {dataset_id}/{protocol_id}: "
                    f"{sorted(statuses)} != {[expected_status]}"
                )
            if eligibility != {exact_match}:
                issues.append(
                    f"incorrect cross-method eligibility for {dataset_id}/{protocol_id}"
                )
            support_report.append(
                {
                    "dataset_id": str(dataset_id),
                    "protocol_id": str(protocol_id),
                    "methods": sorted(methods),
                    "coverage_status": expected_status,
                    "n_matched_run_pairs": int(matched_count),
                    "cross_method_comparison_eligible": bool(exact_match),
                }
            )

    matched_path = tables / "matched_explainer_support.csv"
    if families != {"mlp"}:
        if not matched_path.exists():
            issues.append("matched explainer support artifact is absent")
        else:
            matched = pd.read_csv(matched_path)
            pair_keys = [
                "dataset_id",
                "protocol_id",
                "model_name",
                "seed_pair",
                "pair_type",
                "config_id_t1",
                "config_id_t2",
                "run_id_t1",
                "run_id_t2",
            ]
            missing_matched_columns = sorted(set(pair_keys).difference(matched.columns))
            if missing_matched_columns:
                issues.append(
                    f"matched explainer support is missing keys: {missing_matched_columns}"
                )
            elif matched.duplicated(pair_keys).any():
                issues.append("matched explainer support contains duplicate support keys")
            value_columns = [
                "shap_tko_at_10",
                "shap_spearman_rho",
                "shap_edi",
                "permutation_tko_at_10",
                "permutation_spearman_rho",
                "permutation_edi_pi",
            ]
            if not matched.empty:
                missing_values = [
                    column
                    for column in value_columns
                    if column not in matched.columns or matched[column].isna().any()
                ]
                if missing_values:
                    issues.append(
                        f"matched explainer support has missing comparison values: {missing_values}"
                    )
            actual_matched_counts = (
                matched.groupby(["dataset_id", "protocol_id"], dropna=False)
                .size()
                .to_dict()
                if not matched.empty
                else {}
            )
            for item in support_report:
                key = (item["dataset_id"], item["protocol_id"])
                actual = int(actual_matched_counts.get(key, 0))
                if actual != int(item["n_matched_run_pairs"]):
                    issues.append(
                        f"coverage/matched-support count mismatch for {key[0]}/{key[1]}: "
                        f"{item['n_matched_run_pairs']} != {actual}"
                    )

    # Composite scores are not comparable across explainers: SHAP uses four EDI
    # components while PI uses EDI_PI with two. Any generated trade-off table
    # must therefore rank models separately within each method.
    tradeoff_path = tables / "stability_accuracy_tradeoff.csv"
    if tradeoff_path.exists():
        tradeoff = pd.read_csv(tradeoff_path)
        required_tradeoff = {"method", "composite_metric", "ranking_scope", "tradeoff_rank"}
        missing_tradeoff = sorted(required_tradeoff.difference(tradeoff.columns))
        if missing_tradeoff:
            issues.append(f"trade-off table is missing support-safety fields: {missing_tradeoff}")
        elif not tradeoff.empty:
            if set(tradeoff["ranking_scope"].astype(str)) != {"within_method"}:
                issues.append("trade-off table contains a cross-method ranking")
            expected_composite = {
                method: ("edi_pi" if method == "permutation" else "edi")
                for method in set(tradeoff["method"].astype(str))
            }
            for method, group in tradeoff.groupby("method", dropna=False):
                method_name = str(method)
                if set(group["composite_metric"].astype(str)) != {
                    expected_composite[method_name]
                }:
                    issues.append(f"trade-off table uses the wrong composite for {method_name}")
                observed_ranks = sorted(group["tradeoff_rank"].astype(int).tolist())
                if observed_ranks != list(range(1, len(group) + 1)):
                    issues.append(f"trade-off ranks are not method-local for {method_name}")

    shap_budget_report: dict[str, Any] | None = None
    shap_budget_cfg = experiment.get("shap_budget_analysis", {}) or {}
    if bool(shap_budget_cfg.get("enabled", False)):
        detailed = _read_required(tables / "shap_budget_convergence.csv")
        summary = _read_required(tables / "shap_budget_summary.csv")
        decision_path = tables / "shap_budget_decision.json"
        if not decision_path.exists():
            raise FileNotFoundError(
                f"Required revision artifact is missing: {decision_path}"
            )
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        required_identity_columns = {"case_id", "budget", "repeat"}
        missing_identity_columns = sorted(
            required_identity_columns.difference(detailed.columns)
        )
        if missing_identity_columns:
            issues.append(
                f"SHAP budget artifact is missing identity columns: {missing_identity_columns}"
            )
            observed_budgets: set[int] = set()
            observed_case_ids: set[str] = set()
        else:
            observed_budgets = set(detailed["budget"].astype(int))
            observed_case_ids = set(detailed["case_id"].astype(str))
        expected_budgets = {
            int(value) for value in shap_budget_cfg.get("budgets", [])
        }
        summary_budgets = (
            set(summary["budget"].astype(int)) if "budget" in summary.columns else set()
        )
        if observed_budgets != expected_budgets or summary_budgets != expected_budgets:
            issues.append("SHAP budget artifacts do not cover every configured budget")
        required_budget_columns = {
            "tko_at_k",
            "spearman_rho",
            "relative_l1",
            "sampling_edi",
        }
        missing_budget_columns = sorted(required_budget_columns.difference(detailed.columns))
        if missing_budget_columns:
            issues.append(
                f"SHAP budget artifact is missing columns: {missing_budget_columns}"
            )
        elif not np.isfinite(
            detailed[list(required_budget_columns)].to_numpy(dtype=float)
        ).all():
            issues.append("SHAP budget artifact contains non-finite convergence metrics")
        expected_case_ids = {
            str(
                case.get(
                    "case_id",
                    f"{case['model_name']}__{case['config_id']}__seed{case['seed']}__{case.get('role', 'test')}",
                )
            )
            for case in shap_budget_cfg.get("cases", [])
        }
        if observed_case_ids != expected_case_ids:
            issues.append("SHAP budget artifact case set differs from configuration")
        expected_repeats = int(shap_budget_cfg.get("repeats", 0))
        if not missing_identity_columns:
            repeat_counts = detailed.groupby(["case_id", "budget"])["repeat"].nunique()
            if not repeat_counts.eq(expected_repeats).all():
                issues.append("SHAP budget artifact does not contain every configured repeat")
        frozen_budget = int(decision.get("frozen_total_budget", -1))
        if decision.get("status") != "passed" or frozen_budget not in expected_budgets:
            issues.append("SHAP budget decision is absent or does not freeze a tested budget")
        shap_budget_report = {
            "case_ids": sorted(observed_case_ids),
            "budgets": sorted(observed_budgets),
            "convergence_demonstrated": bool(
                decision.get("convergence_demonstrated", False)
            ),
            "frozen_total_budget": frozen_budget,
            "frozen_n_per_class": int(decision.get("frozen_n_per_class", -1)),
        }

    monitor_report: dict[str, Any] | None = None
    if experiment.get("monitor"):
        alerts = _read_required(tables / "edi_monitor_alerts.csv")
        thresholds = _read_required(tables / "edi_monitor_thresholds.csv")
        exceedance = _read_required(tables / "edi_monitor_benchmark_exceedance.csv")
        expected_percentiles = {
            float(value) for value in experiment["monitor"].get("percentiles", [])
        }
        observed_percentiles = set(thresholds["percentile"].astype(float))
        if expected_percentiles != observed_percentiles:
            issues.append("monitor threshold sweep does not match configured percentiles")
        required_exceedance_columns = {
            "n_baseline_validation_pairs",
            "n_baseline_validation_exceedances",
            "baseline_validation_exceedance_rate",
            "baseline_validation_exceedance_ci_low",
            "baseline_validation_exceedance_ci_high",
            "baseline_validation_alerts_per_100_pairs",
            "n_temporal_shift_pairs",
            "n_temporal_shift_exceedances",
            "temporal_shift_exceedance_rate",
            "temporal_shift_exceedance_ci_low",
            "temporal_shift_exceedance_ci_high",
            "temporal_shift_alerts_per_100_pairs",
        }
        missing_exceedance_columns = sorted(
            required_exceedance_columns.difference(exceedance)
        )
        if missing_exceedance_columns:
            issues.append(
                "monitor benchmark-exceedance artifact is missing columns: "
                f"{missing_exceedance_columns}"
            )
        prohibited_monitor_terms = (
            "precision",
            "recall",
            "specificity",
            "protocol_proxy",
            "_f1",
        )
        prohibited_columns = sorted(
            column
            for column in exceedance.columns
            if any(term in column.lower() for term in prohibited_monitor_terms)
        )
        if prohibited_columns:
            issues.append(
                "monitor benchmark-exceedance artifact uses incident-classification "
                f"terminology without incident labels: {prohibited_columns}"
            )
        if not missing_exceedance_columns:
            for scope in ("baseline_validation", "temporal_shift"):
                n_pairs = exceedance[f"n_{scope}_pairs"].to_numpy(dtype=float)
                n_exceedances = exceedance[f"n_{scope}_exceedances"].to_numpy(dtype=float)
                rates = exceedance[f"{scope}_exceedance_rate"].to_numpy(dtype=float)
                if (
                    np.any(n_pairs <= 0)
                    or np.any(n_exceedances < 0)
                    or np.any(n_exceedances > n_pairs)
                ):
                    issues.append(f"monitor {scope} exceedance counts are invalid")
                    continue
                if not np.allclose(rates, n_exceedances / n_pairs, rtol=0.0, atol=1e-12):
                    issues.append(f"monitor {scope} exceedance rates disagree with counts")
        monitor_report = {
            "alert_rows": len(alerts),
            "threshold_rows": len(thresholds),
            "benchmark_exceedance_rows": len(exceedance),
        }

    resource_report: dict[str, Any] | None = None
    if bool(experiment.get("require_resource_telemetry", False)):
        resource_path = output_root / "provenance" / "resource_usage_summary.json"
        if not resource_path.exists():
            issues.append("required resource telemetry summary is missing")
        else:
            resource_report = json.loads(resource_path.read_text(encoding="utf-8"))
            required_resource_fields = {
                "sample_count",
                "peak_memory_used_mib",
                "minimum_memory_available_mib",
                "initial_swap_used_mib",
                "peak_swap_used_mib",
                "peak_swap_growth_mib",
                "peak_gpu_memory_used_mib",
                "peak_gpu_utilization_pct",
            }
            missing_resource_fields = sorted(
                required_resource_fields.difference(resource_report)
            )
            if missing_resource_fields:
                issues.append(
                    "resource telemetry summary is missing fields: "
                    f"{missing_resource_fields}"
                )
            elif int(resource_report["sample_count"]) < 1:
                issues.append("resource telemetry summary contains no samples")

    report: dict[str, Any] = {
        "status": "failed" if issues else "passed",
        "issues": issues,
        "expected_classifier_runs": expected_runs,
        "observed_classifier_runs": int(predictive["run_id"].nunique()),
        "stability_rows": int(len(stability)),
        "s1_rows": int(len(s1)),
        "attribution_methods": sorted(set(stability["method"].astype(str))),
        "normalization_controls": sorted(
            set(sensitivity["normalization_id"].astype(str))
        ),
        "explainer_support": support_report,
        "explanation_manifests": explanation_manifest_report,
        "sanity": sanity_report,
        "shap_budget": shap_budget_report,
        "monitor": monitor_report,
        "resource_telemetry": resource_report,
        "integrated_gradients": integrated_gradients_report,
    }
    provenance = output_root / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    (provenance / "methodology_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    if issues:
        raise RuntimeError("Revision methodology audit failed: " + "; ".join(issues))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the outputs of a completed benchmark run")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(audit_outputs(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
