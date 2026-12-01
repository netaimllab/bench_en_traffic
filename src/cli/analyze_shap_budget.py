from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.cli.run_explain import _select_predicted_class_shap
from src.common.config import ensure_dirs, read_yaml
from src.common.io import (
    build_feature_lookup,
    get_configured_feature_columns,
    join_manifest_with_features,
    read_table,
    write_table,
)
from src.explainers.shap_explainer import compute_shap_values
from src.metrics.stability import (
    attribution_shift,
    compute_edi,
    rank_correlation,
    sign_stability,
    tko_at_k,
)


def _resolve_path(base: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return (base / path).resolve()


def _balanced_nested_positions(
    frame: pd.DataFrame,
    *,
    label_col: str,
    budgets: list[int],
    seed: int,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Create exact, support-aware class-balanced nested samples."""
    ordered_budgets = sorted(set(int(value) for value in budgets))
    if not ordered_budgets or ordered_budgets[0] <= 0:
        raise ValueError("SHAP budgets must be positive integers")
    classes = sorted(frame[label_col].dropna().unique().tolist())
    if not classes:
        raise ValueError("Cannot sample an empty label universe")

    max_budget = ordered_budgets[-1]
    if len(frame) < max_budget:
        raise ValueError(
            f"Explanation manifest has {len(frame)} rows, below budget {max_budget}"
        )
    available_by_class = {
        class_id: int((frame[label_col] == class_id).sum()) for class_id in classes
    }

    def allocate(budget: int) -> dict[Any, int]:
        quotas = {class_id: 0 for class_id in classes}
        remaining = int(budget)
        while remaining > 0:
            progressed = False
            for class_id in classes:
                if quotas[class_id] >= available_by_class[class_id]:
                    continue
                quotas[class_id] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
            if not progressed:
                raise ValueError(
                    f"Class support cannot satisfy total SHAP budget {budget}"
                )
        return quotas

    quota_by_budget = {budget: allocate(budget) for budget in ordered_budgets}
    rng = np.random.default_rng(seed)
    selected_by_class: dict[Any, np.ndarray] = {}
    for class_id in classes:
        positions = np.flatnonzero(frame[label_col].to_numpy() == class_id)
        required = quota_by_budget[max_budget][class_id]
        selected_by_class[class_id] = rng.permutation(positions)[:required]

    max_positions = np.concatenate(list(selected_by_class.values()))
    sampled = frame.iloc[max_positions].reset_index(drop=True)
    sampled_labels = sampled[label_col].to_numpy()

    nested: dict[int, np.ndarray] = {}
    for budget in ordered_budgets:
        positions: list[np.ndarray] = []
        for class_id in classes:
            available = np.flatnonzero(sampled_labels == class_id)
            take = quota_by_budget[budget][class_id]
            if len(available) < take:
                raise ValueError(
                    f"Nested sample for class {class_id!r} cannot satisfy budget {budget}"
                )
            positions.append(available[:take])
        nested[budget] = np.sort(np.concatenate(positions))
    return sampled, nested


def _batched_predicted_class_shap(
    model: Any,
    x: np.ndarray,
    *,
    model_family: str,
    batch_size: int,
) -> np.ndarray:
    model_classes = np.asarray(model.classes_) if hasattr(model, "classes_") else None
    chunks: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        x_batch = x[start:stop]
        predictions = model.predict(x_batch)
        raw = compute_shap_values(model, x_batch, model_family)
        selected = _select_predicted_class_shap(
            raw,
            predictions,
            class_labels=model_classes,
        )
        chunks.append(np.asarray(selected, dtype=np.float32))
        del raw, selected
    return np.concatenate(chunks, axis=0)


def _comparison_rows(
    *,
    case_id: str,
    config_id: str,
    model_name: str,
    seed: int,
    repeat: int,
    budgets: list[int],
    positions_by_budget: dict[int, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    local_shap: np.ndarray,
    feature_names: list[str],
    w1_ref95: float,
    top_k: int,
    sign_eps: float,
) -> list[dict[str, Any]]:
    reference_budget = max(budgets)
    reference_positions = positions_by_budget[reference_budget]
    rows: list[dict[str, Any]] = []
    reference_classes = sorted(np.unique(y_true[reference_positions]).tolist())
    for budget in budgets:
        candidate_positions = positions_by_budget[budget]
        for class_id in reference_classes:
            reference_mask = (
                (y_true[reference_positions] == class_id)
                & (y_pred[reference_positions] == y_true[reference_positions])
            )
            candidate_mask = (
                (y_true[candidate_positions] == class_id)
                & (y_pred[candidate_positions] == y_true[candidate_positions])
            )
            reference_local = local_shap[reference_positions[reference_mask]]
            candidate_local = local_shap[candidate_positions[candidate_mask]]
            if reference_local.size == 0 or candidate_local.size == 0:
                continue

            reference_abs = np.mean(np.abs(reference_local), axis=0)
            candidate_abs = np.mean(np.abs(candidate_local), axis=0)
            reference_signed = np.mean(reference_local, axis=0)
            candidate_signed = np.mean(candidate_local, axis=0)
            reference_rank = [
                feature_names[index] for index in np.argsort(-reference_abs)
            ]
            candidate_rank = [
                feature_names[index] for index in np.argsort(-candidate_abs)
            ]
            rho, _ = rank_correlation(candidate_abs, reference_abs)
            if not np.isfinite(rho):
                rho = 0.0
            tko = tko_at_k(candidate_rank, reference_rank, k=top_k)
            signs = sign_stability(candidate_signed, reference_signed, eps=sign_eps)
            w1 = attribution_shift(candidate_local, reference_local)
            edi = compute_edi(
                tko=tko,
                rho=rho,
                sign_stab=signs,
                w1_shift=w1,
                w1_ref95=max(float(w1_ref95), 1e-8),
            )
            relative_l1 = float(
                np.abs(candidate_abs - reference_abs).sum()
                / max(np.abs(reference_abs).sum(), 1e-12)
            )
            rows.append(
                {
                    "case_id": case_id,
                    "config_id": config_id,
                    "model_name": model_name,
                    "seed": int(seed),
                    "repeat": int(repeat),
                    "budget": int(budget),
                    "reference_budget": int(reference_budget),
                    "class_id": int(class_id),
                    "n_candidate_correct": int(candidate_local.shape[0]),
                    "n_reference_correct": int(reference_local.shape[0]),
                    "tko_at_k": float(tko),
                    "spearman_rho": float(rho),
                    "sign_stability": float(signs),
                    "w1_shift": float(w1),
                    "sampling_edi": float(edi),
                    "relative_l1": relative_l1,
                }
            )
    return rows


def _summarize_and_decide(
    rows: pd.DataFrame,
    *,
    budgets: list[int],
    thresholds: dict[str, float],
    n_classes: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for (case_id, budget), group in rows.groupby(["case_id", "budget"], dropna=False):
        coverage_by_repeat = group.groupby("repeat")["class_id"].nunique() / float(n_classes)
        row = {
            "case_id": str(case_id),
            "budget": int(budget),
            "n_rows": int(len(group)),
            "n_repeats": int(group["repeat"].nunique()),
            "median_class_coverage": float(coverage_by_repeat.median()),
            "median_tko_at_k": float(group["tko_at_k"].median()),
            "median_spearman_rho": float(group["spearman_rho"].median()),
            "median_relative_l1": float(group["relative_l1"].median()),
            "median_sampling_edi": float(group["sampling_edi"].median()),
            "sampling_edi_q95": float(group["sampling_edi"].quantile(0.95)),
        }
        row["plateau_pass"] = bool(
            row["median_class_coverage"] >= thresholds["min_class_coverage"]
            and row["median_tko_at_k"] >= thresholds["min_median_tko"]
            and row["median_spearman_rho"] >= thresholds["min_median_spearman"]
            and row["median_relative_l1"] <= thresholds["max_median_relative_l1"]
            and row["median_sampling_edi"] <= thresholds["max_median_sampling_edi"]
        )
        summaries.append(row)

    summary = pd.DataFrame(summaries).sort_values(["case_id", "budget"])
    reference_budget = max(budgets)
    candidate_budgets = [value for value in sorted(budgets) if value < reference_budget]
    case_ids = sorted(rows["case_id"].astype(str).unique())
    selected: int | None = None
    for budget in candidate_budgets:
        candidate = summary[summary["budget"] == budget]
        if set(candidate["case_id"].astype(str)) == set(case_ids) and bool(
            candidate["plateau_pass"].all()
        ):
            selected = int(budget)
            break

    convergence_demonstrated = selected is not None
    frozen_budget = int(selected if selected is not None else reference_budget)
    decision = {
        "status": "passed",
        "convergence_demonstrated": convergence_demonstrated,
        "frozen_total_budget": frozen_budget,
        "frozen_n_per_class": int(math.ceil(frozen_budget / max(n_classes, 1))),
        "reference_budget": int(reference_budget),
        "case_ids": case_ids,
        "thresholds": thresholds,
        "interpretation": (
            "Smallest tested budget satisfying every predeclared plateau criterion."
            if convergence_demonstrated
            else "No lower budget satisfied every criterion; freeze the maximum tested budget "
            "without claiming convergence."
        ),
    }
    return summary, decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze TreeSHAP sample-budget convergence")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    experiment = read_yaml(args.config)
    analysis = experiment.get("shap_budget_analysis", {}) or {}
    if not bool(analysis.get("enabled", False)):
        raise ValueError("shap_budget_analysis.enabled must be true")

    budgets = sorted(set(int(value) for value in analysis.get("budgets", [])))
    repeats = int(analysis.get("repeats", 0))
    cases = list(analysis.get("cases", []))
    batch_size = int(analysis.get("batch_size", 1000))
    if len(budgets) < 2 or repeats < 2 or not cases or batch_size <= 0:
        raise ValueError("SHAP budget analysis requires >=2 budgets, >=2 repeats, cases, and batch_size")

    thresholds = {
        "min_class_coverage": float(analysis.get("min_class_coverage", 0.90)),
        "min_median_tko": float(analysis.get("min_median_tko", 0.80)),
        "min_median_spearman": float(analysis.get("min_median_spearman", 0.95)),
        "max_median_relative_l1": float(
            analysis.get("max_median_relative_l1", 0.10)
        ),
        "max_median_sampling_edi": float(
            analysis.get("max_median_sampling_edi", 0.05)
        ),
    }

    output_root = Path(experiment["output_root"]).resolve()
    tables = output_root / "results" / "tables"
    ensure_dirs(tables)
    detailed_path = tables / "shap_budget_convergence.csv"
    summary_path = tables / "shap_budget_summary.csv"
    decision_path = tables / "shap_budget_decision.json"

    predictive = read_table(tables / "predictive_metrics.csv")
    calibration = read_table(tables / "w1_calibration.csv")
    if calibration.empty:
        raise ValueError("W1 calibration must exist before SHAP budget analysis")
    w1_ref95 = float(calibration["w1_ref95"].iloc[0])

    dataset = read_yaml(experiment["dataset_config"])
    label_col = str(dataset.get("label_col", "label"))
    id_col = str(dataset.get("id_col", "sample_id"))
    n_classes = int(dataset.get("label_policy", {}).get("expected_classes", 0))
    feature_frame = read_table(dataset["feature_path"])
    feature_names = get_configured_feature_columns(feature_frame, dataset)
    feature_lookup = build_feature_lookup(
        feature_frame,
        id_col=id_col,
        feature_cols=feature_names,
    )
    del feature_frame
    gc.collect()

    existing = read_table(detailed_path) if detailed_path.exists() else pd.DataFrame()
    all_rows = existing.to_dict(orient="records") if not existing.empty else []
    completed = {
        (str(case_id), int(repeat))
        for (case_id, repeat), group in existing.groupby(["case_id", "repeat"])
        if set(group["budget"].astype(int)) == set(budgets)
    } if not existing.empty else set()

    for case_index, case in enumerate(cases):
        config_id = str(case["config_id"])
        model_name = str(case["model_name"])
        seed = int(case["seed"])
        role = str(case.get("role", "test"))
        case_id = str(
            case.get("case_id", f"{model_name}__{config_id}__seed{seed}__{role}")
        )
        matches = predictive[
            (predictive["config_id"].astype(str) == config_id)
            & (predictive["model_name"].astype(str) == model_name)
            & (predictive["seed"].astype(int) == seed)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one predictive run for SHAP budget case {case_id}, found {len(matches)}"
            )
        run = matches.iloc[0]
        run_id = str(run["run_id"])
        model_family = str(run.get("model_family", model_name))
        if model_family not in {"random_forest", "xgboost", "lightgbm"}:
            raise ValueError(f"SHAP budget case must use a tree model, got {model_family}")

        manifest_path = _resolve_path(output_root, str(run["manifest"]))
        explanation_manifest_path = manifest_path.with_suffix(".explain.parquet")
        require_explanation_manifest = int(
            experiment.get("explanation_manifest_n_per_class", 0)
        ) > 0
        if require_explanation_manifest and not explanation_manifest_path.exists():
            raise FileNotFoundError(
                f"Required explanation manifest is missing: {explanation_manifest_path}"
            )
        manifest = read_table(
            explanation_manifest_path
            if explanation_manifest_path.exists()
            else manifest_path
        )
        manifest = manifest[manifest["role"].astype(str) == role].copy()
        role_frame = join_manifest_with_features(
            manifest,
            feature_lookup,
            manifest_id_col="sample_id",
            feature_id_col=id_col,
        )
        model = joblib.load(output_root / "artifacts" / "models" / f"{run_id}.joblib")
        preprocessor = joblib.load(
            output_root / "artifacts" / "preproc" / f"{run_id}.joblib"
        )

        for repeat in range(repeats):
            if (case_id, repeat) in completed:
                continue
            started = time.perf_counter()
            sampled, positions_by_budget = _balanced_nested_positions(
                role_frame,
                label_col=label_col,
                budgets=budgets,
                seed=seed + 1009 * repeat + 100_003 * case_index,
            )
            x = preprocessor.transform(sampled[feature_names])
            y_true = sampled[label_col].to_numpy(dtype=int)
            y_pred = np.asarray(model.predict(x), dtype=int)
            local = _batched_predicted_class_shap(
                model,
                x,
                model_family=model_family,
                batch_size=batch_size,
            )
            rows = _comparison_rows(
                case_id=case_id,
                config_id=config_id,
                model_name=model_name,
                seed=seed,
                repeat=repeat,
                budgets=budgets,
                positions_by_budget=positions_by_budget,
                y_true=y_true,
                y_pred=y_pred,
                local_shap=local,
                feature_names=feature_names,
                w1_ref95=w1_ref95,
                top_k=int(analysis.get("top_k", 10)),
                sign_eps=float(analysis.get("sign_eps", 1e-6)),
            )
            elapsed = time.perf_counter() - started
            for row in rows:
                row["elapsed_seconds"] = float(elapsed)
            all_rows.extend(rows)
            write_table(pd.DataFrame(all_rows), detailed_path)
            del sampled, x, y_true, y_pred, local
            gc.collect()

    detailed = pd.DataFrame(all_rows)
    if detailed.empty:
        raise RuntimeError("SHAP budget analysis produced no comparison rows")
    summary, decision = _summarize_and_decide(
        detailed,
        budgets=budgets,
        thresholds=thresholds,
        n_classes=n_classes,
    )
    write_table(summary, summary_path)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
