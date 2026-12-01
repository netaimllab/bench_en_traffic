from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import ensure_dirs, read_yaml
from src.common.io import build_feature_lookup, get_configured_feature_columns, join_manifest_with_features, read_table, write_table
from src.explainers.aggregator import aggregate_attributions_by_class
from src.explainers.ig_audit import bind_role, diagnose_role, validate_roles
from src.explainers.integrated_gradients import (
    compute_integrated_gradients,
    integrated_gradients_completeness_error,
)
from src.explainers.lime_explainer import compute_lime_local_importance
from src.explainers.permutation import compute_permutation_importance
from src.explainers.shap_explainer import compute_shap_values


def _resolve_path(base: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return (base / p).resolve()


def _sample_per_class(df: pd.DataFrame, label_col: str, n_per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, group in df.groupby(label_col, dropna=False):
        n_take = min(n_per_class, len(group))
        idx = rng.choice(group.index.to_numpy(), size=n_take, replace=False)
        rows.append(group.loc[idx])
    return pd.concat(rows, axis=0).sort_index() if rows else df.iloc[:0].copy()


def _cap_samples(df: pd.DataFrame, *, label_col: str, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df
    # Stratified downsampling via index-based selection — avoids creating the
    # unused remainder DataFrame that train_test_split produces.
    rng = np.random.default_rng(seed)
    per_class = max(1, max_samples // max(df[label_col].nunique(), 1))
    keep_idx = []
    for _, grp in df.groupby(label_col, group_keys=False):
        n_take = min(len(grp), per_class)
        chosen = rng.choice(grp.index.to_numpy(), size=n_take, replace=False)
        keep_idx.extend(chosen)
    return df.loc[keep_idx].copy()


def _select_predicted_class_shap(
    shap_values: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_labels: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(shap_values)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"Unsupported SHAP array shape {arr.shape}; expected 2D or 3D.")

    # Expected multiclass shape: (n_samples, n_classes, n_features)
    n_samples = arr.shape[0]
    if n_samples != len(y_pred):
        raise ValueError(
            f"SHAP sample dimension ({n_samples}) does not match y_pred length ({len(y_pred)})."
        )
    n_shap_classes = arr.shape[1]
    if class_labels is None:
        class_indices = np.asarray(y_pred, dtype=int)
    else:
        labels = np.asarray(class_labels)
        if labels.ndim != 1:
            raise ValueError(f"class_labels must be 1D, got shape {labels.shape}")

        if len(labels) == n_shap_classes:
            # Exact match: model.classes_ aligns 1:1 with SHAP output axis
            label_to_idx = {label: idx for idx, label in enumerate(labels)}
        elif len(labels) < n_shap_classes:
            # SHAP returned more classes than model.classes_ (common with
            # LightGBM/XGBoost when integer labels are non-contiguous, e.g.,
            # labels {0,3,5,12,...} cause num_class = max_label+1 internally).
            # In this case SHAP axis i corresponds to internal class i, and
            # model.classes_ are the actual label values used as direct indices.
            try:
                int_labels = labels.astype(int)
                if int_labels.max() < n_shap_classes:
                    # Labels ARE the SHAP axis indices (e.g., label 5 -> axis 5)
                    label_to_idx = {label: int(label) for label in labels}
                else:
                    # Fallback: positional mapping
                    label_to_idx = {label: idx for idx, label in enumerate(labels)}
            except (ValueError, TypeError):
                label_to_idx = {label: idx for idx, label in enumerate(labels)}
        else:
            raise ValueError(
                f"class_labels ({len(labels)}) exceeds SHAP class axis ({n_shap_classes}); "
                "cannot map predictions to SHAP output."
            )
        class_indices = np.array([label_to_idx.get(label, -1) for label in y_pred], dtype=int)

    valid = (class_indices >= 0) & (class_indices < n_shap_classes)
    if not valid.all():
        n_bad = int((~valid).sum())
        raise ValueError(
            f"{n_bad}/{len(class_indices)} predicted labels could not be mapped to SHAP class axis "
            f"(SHAP classes={n_shap_classes}, labels range=[{class_labels.min()}, {class_labels.max()}])."
        )
    return arr[np.arange(n_samples), class_indices, :]


def _save_attribution_artifacts(
    *,
    out_dir: Path,
    suffix: str,
    local_shap: np.ndarray,
    sampled: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_cols: list[str],
    correct_only_global: bool,
    artifact_prefix: str = "shap",
) -> None:
    local_name = f"local_{artifact_prefix}{suffix}.npy"
    meta_name = f"local_{artifact_prefix}_meta{suffix}.csv"
    abs_name = f"global_{artifact_prefix}_abs{suffix}.csv"
    signed_name = f"global_{artifact_prefix}_signed{suffix}.csv"

    np.save(out_dir / local_name, local_shap)

    sample_meta = sampled[["sample_id", "label"]].copy()
    sample_meta["y_pred"] = y_pred
    write_table(sample_meta, out_dir / meta_name)

    classes = np.unique(y_true)
    abs_df, signed_df = aggregate_attributions_by_class(
        local_shap,
        y_true=y_true,
        y_pred=y_pred,
        classes=classes,
        feature_names=feature_cols,
        correct_only=correct_only_global,
    )
    write_table(abs_df, out_dir / abs_name)
    write_table(signed_df, out_dir / signed_name)


def _lime_stochasticity_audit(
    model: Any,
    x_train: np.ndarray,
    x_samples: np.ndarray,
    *,
    feature_names: list[str],
    seeds: list[int],
    num_samples: int = 5000,
) -> pd.DataFrame:
    """Run LIME with multiple seeds on the same samples; report per-feature variance."""
    all_attrs = []
    for seed in seeds:
        local = compute_lime_local_importance(
            model,
            x_train=x_train,
            x_samples=x_samples,
            feature_names=feature_names,
            num_samples=num_samples,
            random_state=seed,
        )
        all_attrs.append(local)  # (n_samples, n_features)

    stacked = np.stack(all_attrs, axis=0)  # (n_seeds, n_samples, n_features)
    # Per-sample, per-feature std across seeds
    per_sample_std = np.std(stacked, axis=0)  # (n_samples, n_features)
    # Per-sample, per-feature mean across seeds
    per_sample_mean = np.mean(np.abs(stacked), axis=0)

    rows = []
    for j, feat in enumerate(feature_names):
        rows.append({
            "feature": feat,
            "mean_abs_attr": float(np.mean(per_sample_mean[:, j])),
            "mean_std_across_seeds": float(np.mean(per_sample_std[:, j])),
            "max_std_across_seeds": float(np.max(per_sample_std[:, j])),
            "cv": float(np.mean(per_sample_std[:, j]) / max(np.mean(per_sample_mean[:, j]), 1e-10)),
            "n_seeds": len(seeds),
            "n_samples": x_samples.shape[0],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explanation extraction")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    dataset_cfg = read_yaml(exp_cfg["dataset_config"])
    output_root = Path(exp_cfg.get("output_root", ".")).resolve()

    id_col = dataset_cfg.get("id_col", "sample_id")
    label_col = dataset_cfg.get("label_col", "label")

    feature_df = read_table(dataset_cfg["feature_path"])
    feature_cols = get_configured_feature_columns(feature_df, dataset_cfg)
    feature_view = build_feature_lookup(feature_df, id_col=id_col, feature_cols=feature_cols)

    metrics_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("predictive_metrics.csv not found. Run training first.")

    runs_df = read_table(metrics_path)
    if "dataset_id" in runs_df.columns:
        runs_df = runs_df[runs_df["dataset_id"].astype(str) == str(dataset_cfg["dataset_id"])].copy()
    allowed_protocols_raw = exp_cfg.get("protocol_ids")
    if allowed_protocols_raw and "protocol_id" in runs_df.columns:
        allowed_protocols = set(str(p) for p in allowed_protocols_raw)
        runs_df = runs_df[runs_df["protocol_id"].astype(str).isin(allowed_protocols)].copy()
    allowed_config_ids_raw = exp_cfg.get("allowed_config_ids")
    if allowed_config_ids_raw and "config_id" in runs_df.columns:
        allowed_config_ids = set(str(c) for c in allowed_config_ids_raw)
        runs_df = runs_df[runs_df["config_id"].astype(str).isin(allowed_config_ids)].copy()
    model_seed_list_raw = exp_cfg.get("model_seed_list")
    if model_seed_list_raw and "seed" in runs_df.columns:
        allowed_model_seeds = set(int(s) for s in model_seed_list_raw)
        runs_df = runs_df[runs_df["seed"].astype(int).isin(allowed_model_seeds)].copy()
    elif "seed" in runs_df.columns and exp_cfg.get("seed_list"):
        allowed_split_seeds = set(int(s) for s in exp_cfg.get("seed_list", []))
        runs_df = runs_df[runs_df["seed"].astype(int).isin(allowed_split_seeds)].copy()
    explain_cfg = exp_cfg.get("explain", {})
    n_per_class = int(explain_cfg.get("n_per_class", 100))
    enable_shap = bool(explain_cfg.get("enable_shap", False))
    enable_integrated_gradients = bool(
        explain_cfg.get("enable_integrated_gradients", True)
    )
    ig_steps = int(explain_cfg.get("integrated_gradients_steps", 32))
    ig_batch_size = int(explain_cfg.get("integrated_gradients_batch_size", 256))
    ig_repeatability_samples = int(
        explain_cfg.get("integrated_gradients_repeatability_samples", 10)
    )
    correct_only_global = bool(explain_cfg.get("correct_only_global", True))
    perm_n_repeats = int(explain_cfg.get("permutation_n_repeats", 10))
    perm_max_samples = int(explain_cfg.get("permutation_max_samples", 0))
    background_max_samples = int(explain_cfg.get("background_max_samples", 20000))
    shap_skip_models = set(explain_cfg.get("shap_skip_models", []))
    shap_n_per_class_override: dict[str, int] = {
        str(k): int(v) for k, v in explain_cfg.get("shap_n_per_class_override", {}).items()
    }

    runtime_path = output_root / "results" / "tables" / "explainer_runtime.csv"
    runtime_by_run: dict[str, dict[str, Any]] = {}
    if runtime_path.exists():
        prior_runtime = read_table(runtime_path)
        if "run_id" in prior_runtime.columns:
            eligible_run_ids = set(runs_df["run_id"].astype(str))
            prior_runtime = prior_runtime[
                prior_runtime["run_id"].astype(str).isin(eligible_run_ids)
            ]
            runtime_by_run = {
                str(row["run_id"]): row.to_dict()
                for _, row in prior_runtime.drop_duplicates("run_id", keep="last").iterrows()
            }
    checkpoint_root = output_root / "results" / "checkpoints" / "explanations"
    for checkpoint in checkpoint_root.glob("*/runtime.json"):
        row = json.loads(checkpoint.read_text(encoding="utf-8"))
        run_id = str(row.get("run_id", ""))
        if run_id in set(runs_df["run_id"].astype(str)):
            runtime_by_run[run_id] = row

    for _, run in runs_df.iterrows():
        run_id = str(run["run_id"])
        manifest_path = _resolve_path(output_root, str(run["manifest"]))
        model_name = str(run["model_name"])
        model_family = str(run.get("model_family", model_name))
        seed = int(run["seed"])

        model_path = output_root / "artifacts" / "models" / f"{run_id}.joblib"
        preproc_path = output_root / "artifacts" / "preproc" / f"{run_id}.joblib"
        if not model_path.exists() or not preproc_path.exists() or not manifest_path.exists():
            continue

        model = joblib.load(model_path)
        preproc = joblib.load(preproc_path)
        model_classes = np.asarray(model.classes_) if hasattr(model, "classes_") else None

        manifest = read_table(manifest_path)
        merged = join_manifest_with_features(manifest, feature_view, manifest_id_col="sample_id", feature_id_col=id_col)
        test_df = merged[merged["role"] == "test"].copy()
        train_df = merged[merged["role"] == "train"].copy()
        explanation_manifest_path = manifest_path.with_suffix(".explain.parquet")
        require_explanation_manifest = int(
            exp_cfg.get("explanation_manifest_n_per_class", 0)
        ) > 0
        if require_explanation_manifest and not explanation_manifest_path.exists():
            raise FileNotFoundError(
                f"Required explanation manifest is missing: {explanation_manifest_path}"
            )
        attribution_manifest = (
            read_table(explanation_manifest_path)
            if explanation_manifest_path.exists()
            else manifest
        )
        attribution_merged = join_manifest_with_features(
            attribution_manifest,
            feature_view,
            manifest_id_col="sample_id",
            feature_id_col=id_col,
        )
        attribution_test_df = attribution_merged[
            attribution_merged["role"] == "test"
        ].copy()
        attribution_train_df = attribution_merged[
            attribution_merged["role"] == "train"
        ].copy()
        protocol_id = str(manifest["protocol_id"].iloc[0]) if "protocol_id" in manifest.columns else "unknown"
        if test_df.empty or attribution_test_df.empty:
            continue

        attribution_prefix = "ig" if model_family == "mlp" else "shap"
        # Resume only when both PI and the family-appropriate attribution exist.
        out_dir_check = output_root / "results" / "checkpoints" / "explanations" / run_id
        attribution_file = out_dir_check / f"local_{attribution_prefix}.npy"
        if (
            (out_dir_check / "global_permutation.csv").exists()
            and attribution_file.exists()
            and run_id in runtime_by_run
        ):
            if model_family == "mlp":
                diagnostic_path = out_dir_check / "ig_role_diagnostics.json"
                if not diagnostic_path.exists():
                    raise RuntimeError(
                        f"Legacy IG checkpoint lacks role diagnostics: {run_id}. "
                        "Preserve it and run src.cli.audit_ig_roles in a separate output root."
                    )
                issues = validate_roles(
                    json.loads(diagnostic_path.read_text()), run_id=run_id,
                    protocol=protocol_id, directory=out_dir_check,
                    gates=exp_cfg.get("integrated_gradients_audit", {}), steps=ig_steps,
                )
                if issues:
                    raise RuntimeError("; ".join(issues))
            continue

        # Use per-model SHAP sample override if configured (e.g., RF gets fewer SHAP samples)
        effective_n_per_class = shap_n_per_class_override.get(
            model_name,
            shap_n_per_class_override.get(model_family, n_per_class),
        )
        sampled = _sample_per_class(attribution_test_df, label_col=label_col, n_per_class=effective_n_per_class, seed=seed)
        train_bg_df = _cap_samples(train_df, label_col=label_col, max_samples=background_max_samples, seed=seed)
        x_train_bg = preproc.transform(train_bg_df[feature_cols]) if not train_bg_df.empty else None
        x_sample = preproc.transform(sampled[feature_cols])
        y_sample = sampled[label_col].to_numpy()
        y_pred_sample = model.predict(x_sample)

        perm_df = _cap_samples(test_df, label_col=label_col, max_samples=perm_max_samples, seed=seed)
        x_test_perm = preproc.transform(perm_df[feature_cols])
        y_test_perm = perm_df[label_col].to_numpy()

        perm = compute_permutation_importance(
            model,
            x_test_perm,
            y_test_perm,
            n_repeats=perm_n_repeats,
            random_state=seed,
        )
        perm_df = pd.DataFrame({"feature": feature_cols, "importance": perm})

        out_dir = output_root / "results" / "checkpoints" / "explanations" / run_id
        ensure_dirs(out_dir)
        write_table(perm_df.sort_values("importance", ascending=False), out_dir / "global_permutation.csv")

        run_shap_for_model = (
            enable_shap
            and model_family != "mlp"
            and model_name not in shap_skip_models
            and model_family not in shap_skip_models
        )
        if run_shap_for_model:
            raw_shap_values = compute_shap_values(
                model, x_sample, model_family, background=x_train_bg
            )
            local_shap = _select_predicted_class_shap(raw_shap_values, y_pred_sample, class_labels=model_classes)
            _save_attribution_artifacts(
                out_dir=out_dir,
                suffix="",
                local_shap=local_shap,
                sampled=sampled,
                y_true=y_sample,
                y_pred=y_pred_sample,
                feature_cols=feature_cols,
                correct_only_global=correct_only_global,
                artifact_prefix="shap",
            )

            if protocol_id == "S2_forward_time" and not attribution_train_df.empty:
                sampled_train = _sample_per_class(attribution_train_df, label_col=label_col, n_per_class=effective_n_per_class, seed=seed)
                if not sampled_train.empty:
                    x_sample_train = preproc.transform(sampled_train[feature_cols])
                    y_sample_train = sampled_train[label_col].to_numpy()
                    y_pred_sample_train = model.predict(x_sample_train)
                    raw_shap_train = compute_shap_values(
                        model,
                        x_sample_train,
                        model_family,
                        background=x_train_bg,
                    )
                    local_shap_train = _select_predicted_class_shap(
                        raw_shap_train,
                        y_pred_sample_train,
                        class_labels=model_classes,
                    )
                    _save_attribution_artifacts(
                        out_dir=out_dir,
                        suffix="_train",
                        local_shap=local_shap_train,
                        sampled=sampled_train,
                        y_true=y_sample_train,
                        y_pred=y_pred_sample_train,
                        feature_cols=feature_cols,
                        correct_only_global=correct_only_global,
                        artifact_prefix="shap",
                    )

        ig_enabled_for_run = model_family == "mlp" and enable_integrated_gradients
        ig_mean_completeness_error = float("nan")
        ig_max_completeness_error = float("nan")
        ig_repeatability_max_abs_difference = float("nan")
        ig_roles: dict[str, Any] = {}
        if ig_enabled_for_run:
            target_indices = model.predict_class_indices(x_sample)
            local_ig = compute_integrated_gradients(
                model,
                x_sample,
                background=x_train_bg,
                target_indices=target_indices,
                steps=ig_steps,
                batch_size=ig_batch_size,
            )
            completeness = integrated_gradients_completeness_error(
                model,
                x_sample,
                local_ig,
                background=x_train_bg,
                target_indices=target_indices,
            )
            ig_mean_completeness_error = float(np.mean(completeness))
            ig_max_completeness_error = float(np.max(completeness))
            n_repeat = min(max(ig_repeatability_samples, 0), len(x_sample))
            if n_repeat > 0:
                repeated_ig = compute_integrated_gradients(
                    model,
                    x_sample[:n_repeat],
                    background=x_train_bg,
                    target_indices=target_indices[:n_repeat],
                    steps=ig_steps,
                    batch_size=ig_batch_size,
                )
                ig_repeatability_max_abs_difference = float(
                    np.max(np.abs(repeated_ig - local_ig[:n_repeat]))
                )
            _save_attribution_artifacts(
                out_dir=out_dir,
                suffix="",
                local_shap=local_ig,
                sampled=sampled,
                y_true=y_sample,
                y_pred=y_pred_sample,
                feature_cols=feature_cols,
                correct_only_global=correct_only_global,
                artifact_prefix="ig",
            )
            ig_roles["test"] = bind_role({
                "n_sampled": len(x_sample), "n_features": x_sample.shape[1],
                "steps": ig_steps,
                "mean_completeness_error": ig_mean_completeness_error,
                "max_completeness_error": ig_max_completeness_error,
                "repeatability_n_samples": n_repeat,
                "repeatability_max_abs_difference": ig_repeatability_max_abs_difference,
                "repeatability_selection": "first_n_saved_rows",
            }, out_dir, "test")
            if protocol_id == "S2_forward_time" and not attribution_train_df.empty:
                sampled_train = _sample_per_class(
                    attribution_train_df,
                    label_col=label_col,
                    n_per_class=effective_n_per_class,
                    seed=seed,
                )
                if not sampled_train.empty:
                    x_sample_train = preproc.transform(sampled_train[feature_cols])
                    y_sample_train = sampled_train[label_col].to_numpy()
                    y_pred_sample_train = model.predict(x_sample_train)
                    target_train = model.predict_class_indices(x_sample_train)
                    local_ig_train = compute_integrated_gradients(
                        model,
                        x_sample_train,
                        background=x_train_bg,
                        target_indices=target_train,
                        steps=ig_steps,
                        batch_size=ig_batch_size,
                    )
                    _save_attribution_artifacts(
                        out_dir=out_dir,
                        suffix="_train",
                        local_shap=local_ig_train,
                        sampled=sampled_train,
                        y_true=y_sample_train,
                        y_pred=y_pred_sample_train,
                        feature_cols=feature_cols,
                        correct_only_global=correct_only_global,
                        artifact_prefix="ig",
                    )
                    ig_roles["train"] = bind_role(diagnose_role(
                        model, x_sample_train, local_ig_train, background=x_train_bg,
                        target_indices=target_train, steps=ig_steps,
                        batch_size=ig_batch_size, n_repeat=ig_repeatability_samples,
                    ), out_dir, "train")
            role_report = {"schema_version": 1, "run_id": run_id, "roles": ig_roles}
            (out_dir / "ig_role_diagnostics.json").write_text(
                json.dumps(role_report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
            # Keep failed diagnostics, but never mark the run complete or resume it.
            role_issues = validate_roles(
                role_report, run_id=run_id, protocol=protocol_id, directory=out_dir,
                gates=exp_cfg.get("integrated_gradients_audit", {}), steps=ig_steps,
            )
            if role_issues:
                raise RuntimeError("; ".join(role_issues))

        # LIME extraction (scoped to eligible models)
        enable_lime = bool(explain_cfg.get("enable_lime", False))
        lime_n_per_class = int(explain_cfg.get("lime_n_per_class", 100))
        lime_num_samples = int(explain_cfg.get("lime_num_samples", 5000))
        lime_models = set(explain_cfg.get("lime_model_names", ["xgboost", "lightgbm"]))
        if enable_lime and (model_name in lime_models or model_family in lime_models):
            lime_sampled = _sample_per_class(attribution_test_df, label_col=label_col, n_per_class=lime_n_per_class, seed=seed)
            if not lime_sampled.empty:
                x_lime = preproc.transform(lime_sampled[feature_cols])
                lime_local = compute_lime_local_importance(
                    model,
                    x_train=x_train_bg if x_train_bg is not None else x_lime,
                    x_samples=x_lime,
                    feature_names=feature_cols,
                    num_samples=lime_num_samples,
                    random_state=seed,
                )
                np.save(out_dir / "local_lime.npy", lime_local)
                lime_meta = lime_sampled[["sample_id", "label"]].copy()
                lime_meta["y_pred"] = model.predict(x_lime)
                write_table(lime_meta, out_dir / "local_lime_meta.csv")

        runtime_by_run[run_id] = {
                "run_id": run_id,
                "model_name": model_name,
                "model_family": model_family,
                "protocol_id": protocol_id,
                "n_test": int(len(test_df)),
                "n_test_perm": int(len(y_test_perm)),
                "n_sampled": int(len(sampled)),
                "n_attribution_test_available": int(len(attribution_test_df)),
                "n_attribution_train_available": int(len(attribution_train_df)),
                "explanation_manifest": str(explanation_manifest_path),
                "n_train": int(len(train_df)),
                "n_train_background": int(len(train_bg_df)),
                "shap_enabled": int(enable_shap),
                "integrated_gradients_enabled": int(ig_enabled_for_run),
                "attribution_method": (
                    "integrated_gradients" if ig_enabled_for_run else "shap"
                ),
                "ig_steps": ig_steps if ig_enabled_for_run else 0,
                "ig_mean_completeness_error": ig_mean_completeness_error,
                "ig_max_completeness_error": ig_max_completeness_error,
                "ig_repeatability_n_samples": (
                    min(max(ig_repeatability_samples, 0), len(x_sample))
                    if ig_enabled_for_run
                    else 0
                ),
                "ig_repeatability_max_abs_difference": (
                    ig_repeatability_max_abs_difference
                ),
                "lime_enabled": int(
                    enable_lime and (model_name in lime_models or model_family in lime_models)
                ),
                "correct_only_global": int(correct_only_global),
            }
        (out_dir / "runtime.json").write_text(
            json.dumps(runtime_by_run[run_id], indent=2, sort_keys=True),
            encoding="utf-8",
        )

    runtime_df = pd.DataFrame(runtime_by_run.values())
    if not runtime_df.empty:
        runtime_df = runtime_df.sort_values("run_id").reset_index(drop=True)
    ensure_dirs(runtime_path.parent)
    write_table(runtime_df, runtime_path)
    print(f"Saved explanation artifacts and runtime table to {runtime_path}")

    # Repeat LIME on the first eligible model and split using five seeds.
    lime_audit_seeds = [42, 43, 44, 45, 46]
    lime_audit_n = int(explain_cfg.get("lime_audit_n_per_class", 50))
    if enable_lime and runs_df is not None and not runs_df.empty:
        audit_done = False
        for _, run in runs_df.iterrows():
            if audit_done:
                break
            model_name_audit = str(run["model_name"])
            if model_name_audit not in lime_models:
                continue
            run_id_audit = str(run["run_id"])
            manifest_path_audit = _resolve_path(output_root, str(run["manifest"]))
            model_path_audit = output_root / "artifacts" / "models" / f"{run_id_audit}.joblib"
            preproc_path_audit = output_root / "artifacts" / "preproc" / f"{run_id_audit}.joblib"
            if not model_path_audit.exists() or not preproc_path_audit.exists():
                continue

            model_audit = joblib.load(model_path_audit)
            preproc_audit = joblib.load(preproc_path_audit)
            manifest_audit = read_table(manifest_path_audit)
            merged_audit = join_manifest_with_features(
                manifest_audit,
                feature_view,
                manifest_id_col="sample_id",
                feature_id_col=id_col,
            )
            test_audit = merged_audit[merged_audit["role"] == "test"].copy()
            train_audit = merged_audit[merged_audit["role"] == "train"].copy()
            if test_audit.empty or train_audit.empty:
                continue

            sampled_audit = _sample_per_class(test_audit, label_col=label_col, n_per_class=lime_audit_n, seed=42)
            if sampled_audit.empty:
                continue

            train_audit_bg = _cap_samples(
                train_audit,
                label_col=label_col,
                max_samples=background_max_samples,
                seed=42,
            )
            x_train_audit = preproc_audit.transform(train_audit_bg[feature_cols])
            x_audit = preproc_audit.transform(sampled_audit[feature_cols])
            audit_df = _lime_stochasticity_audit(
                model_audit,
                x_train=x_train_audit,
                x_samples=x_audit,
                feature_names=feature_cols,
                seeds=lime_audit_seeds,
            )
            audit_df.insert(0, "model_name", model_name_audit)
            audit_df.insert(1, "run_id", run_id_audit)
            audit_path = output_root / "results" / "tables" / "lime_stochasticity.csv"
            write_table(audit_df, audit_path)
            print(f"Saved LIME stochasticity audit to {audit_path}")
            audit_done = True


if __name__ == "__main__":
    main()
