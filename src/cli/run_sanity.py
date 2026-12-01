from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from src.common.config import ensure_dirs, read_yaml
from src.common.io import (
    build_feature_lookup,
    get_configured_feature_columns,
    join_manifest_with_features,
    read_table,
)
from src.explainers.permutation import compute_permutation_importance
from src.metrics.stability import rank_correlation, tko_at_k


SANITY_METRICS = (
    "tko_at_10",
    "spearman_rho",
    "kendall_tau",
    "mean_abs_ratio",
)
SANITY_RANDOMIZATION_TYPES = (
    "original",
    "model_random",
    "label_random",
)
SANITY_COLUMNS = [
    "run_id",
    "dataset_id",
    "protocol_id",
    "config_id",
    "model_name",
    "seed",
    "method",
    "randomization_type",
    "metric",
    "value",
    "n_features",
    "n_eval",
]
SANITY_KEY_COLUMNS = ["run_id", "method", "randomization_type", "metric"]


def _resolve_path(base: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return (base / p).resolve()


def _sample_per_class(df: pd.DataFrame, *, label_col: str, n_per_class: int, seed: int) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if n_per_class <= 0:
        return df.copy()
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby(label_col, dropna=False):
        n_take = min(int(n_per_class), len(grp))
        idx = rng.choice(grp.index.to_numpy(), size=n_take, replace=False)
        parts.append(grp.loc[idx])
    return pd.concat(parts, axis=0).sort_index() if parts else df.iloc[:0].copy()


def _cap_samples(df: pd.DataFrame, *, label_col: str, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df
    try:
        capped, _ = train_test_split(
            df,
            train_size=int(max_samples),
            random_state=int(seed),
            stratify=df[label_col],
        )
    except ValueError:
        capped, _ = train_test_split(
            df,
            train_size=int(max_samples),
            random_state=int(seed),
            stratify=None,
        )
    return capped.copy()


def _safe_permutation(model: Any, x: np.ndarray, y: np.ndarray, *, n_repeats: int, random_state: int) -> np.ndarray | None:
    try:
        return compute_permutation_importance(
            model,
            x,
            y,
            n_repeats=n_repeats,
            random_state=random_state,
        )
    except Exception:
        return None


def _importance_metrics(orig: np.ndarray, perturbed: np.ndarray) -> dict[str, float]:
    rank_o = [str(i) for i in np.argsort(-np.abs(orig))]
    rank_p = [str(i) for i in np.argsort(-np.abs(perturbed))]
    rho, tau = rank_correlation(orig, perturbed)
    if np.isnan(rho):
        rho = 0.0
    if np.isnan(tau):
        tau = 0.0
    ratio = float(np.mean(np.abs(orig)) / max(float(np.mean(np.abs(perturbed))), 1e-12))
    return {
        "tko_at_10": float(tko_at_k(rank_o, rank_p, k=10)),
        "spearman_rho": float(rho),
        "kendall_tau": float(tau),
        "mean_abs_ratio": float(ratio),
    }


def _pick_run_subset(runs_df: pd.DataFrame, max_runs: int | None) -> pd.DataFrame:
    if runs_df.empty or max_runs is None or max_runs <= 0 or len(runs_df) <= max_runs:
        return runs_df.sort_values(
            ["model_name", "protocol_id", "config_id", "seed", "run_id"],
            kind="stable",
        ).reset_index(drop=True)

    # Round-robin selection prevents a final head() from dropping later groups.
    groups = [
        grp.sort_values(["config_id", "seed", "run_id"], kind="stable").reset_index(drop=True)
        for _, grp in runs_df.groupby(
            ["model_name", "protocol_id"],
            dropna=False,
            sort=True,
        )
    ]
    picked: list[pd.DataFrame] = []
    depth = 0
    while len(picked) < max_runs:
        added = False
        for grp in groups:
            if depth >= len(grp):
                continue
            picked.append(grp.iloc[[depth]])
            added = True
            if len(picked) >= max_runs:
                break
        if not added:
            break
        depth += 1
    if not picked:
        return runs_df.iloc[:0].copy()
    return pd.concat(picked, axis=0, ignore_index=True)


def _empty_sanity_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SANITY_COLUMNS)


def _complete_sanity_run_ids(frame: pd.DataFrame) -> set[str]:
    required = {
        (randomization_type, metric)
        for randomization_type in SANITY_RANDOMIZATION_TYPES
        for metric in SANITY_METRICS
    }
    if frame.empty or not set(SANITY_KEY_COLUMNS + ["value"]).issubset(frame.columns):
        return set()

    complete: set[str] = set()
    for run_id, group in frame.groupby("run_id", dropna=False):
        observed = set(
            zip(
                group["randomization_type"].astype(str),
                group["metric"].astype(str),
                strict=False,
            )
        )
        values = pd.to_numeric(group["value"], errors="coerce").to_numpy(dtype=float)
        if observed == required and np.isfinite(values).all():
            complete.add(str(run_id))
    return complete


def _merge_sanity_rows(existing: pd.DataFrame, new_rows: list[dict[str, Any]]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if not existing.empty:
        frames.append(existing.copy())
    if new_rows:
        frames.append(pd.DataFrame(new_rows))
    if not frames:
        return _empty_sanity_frame()

    merged = pd.concat(frames, axis=0, ignore_index=True)
    for column in SANITY_COLUMNS:
        if column not in merged.columns:
            merged[column] = np.nan
    merged = (
        merged[SANITY_COLUMNS]
        .drop_duplicates(SANITY_KEY_COLUMNS, keep="last")
        .sort_values(
            ["model_name", "protocol_id", "config_id", "seed", "run_id",
             "randomization_type", "metric"],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    return merged


def _write_sanity_atomic(frame: pd.DataFrame, path: Path) -> None:
    ensure_dirs(path.parent)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explainability sanity checks (model/label randomization)")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    dataset_cfg = read_yaml(exp_cfg["dataset_config"])
    output_root = Path(exp_cfg.get("output_root", ".")).resolve()

    sanity_cfg = exp_cfg.get("sanity", {})
    source_output_root = Path(
        sanity_cfg.get("source_output_root", output_root)
    ).resolve()
    resume_from_raw = sanity_cfg.get("resume_from_path")
    resume_from_path = (
        Path(str(resume_from_raw)).resolve() if resume_from_raw else None
    )
    max_runs = sanity_cfg.get("max_runs")
    max_runs = int(max_runs) if max_runs is not None else None
    n_repeats = int(sanity_cfg.get("n_repeats", 5))
    n_per_class = int(sanity_cfg.get("eval_n_per_class", 200))
    train_max_samples = int(sanity_cfg.get("train_max_samples", 100000))
    representative_config_ids = {
        str(value) for value in sanity_cfg.get("representative_config_ids", [])
    }
    sanity_seed_list = {
        int(value) for value in sanity_cfg.get("seed_list", [])
    }
    sanity_model_names = {
        str(value) for value in sanity_cfg.get("model_names", [])
    }
    resume = bool(sanity_cfg.get("resume", False))
    require_complete_coverage = bool(
        sanity_cfg.get("require_complete_coverage", False)
    )

    id_col = dataset_cfg.get("id_col", "sample_id")
    label_col = dataset_cfg.get("label_col", "label")
    out_path = output_root / "results" / "tables" / "sanity_checks.csv"

    feature_df = read_table(dataset_cfg["feature_path"])
    feature_cols = get_configured_feature_columns(feature_df, dataset_cfg)
    feature_view = build_feature_lookup(feature_df, id_col=id_col, feature_cols=feature_cols)

    metrics_path = source_output_root / "results" / "tables" / "predictive_metrics.csv"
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
    if sanity_seed_list:
        runs_df = runs_df[
            runs_df["seed"].astype(int).isin(sanity_seed_list)
        ].copy()
    if representative_config_ids:
        runs_df = runs_df[
            runs_df["config_id"].astype(str).isin(representative_config_ids)
        ].copy()
    if sanity_model_names:
        runs_df = runs_df[
            runs_df["model_name"].astype(str).isin(sanity_model_names)
        ].copy()
    if runs_df.empty:
        _write_sanity_atomic(_empty_sanity_frame(), out_path)
        print(f"Saved sanity checks to {out_path}")
        return

    runs_df = _pick_run_subset(runs_df, max_runs=max_runs)
    selected_run_ids = set(runs_df["run_id"].astype(str))
    resume_path = (
        out_path
        if out_path.exists()
        else resume_from_path
    )
    if resume and resume_path is not None and resume_path.exists():
        existing = read_table(resume_path)
        if not existing.empty and "run_id" in existing.columns:
            existing = existing[
                existing["run_id"].astype(str).isin(selected_run_ids)
            ].copy()
        else:
            existing = _empty_sanity_frame()
    else:
        existing = _empty_sanity_frame()
    out_df = _merge_sanity_rows(existing, [])
    completed_run_ids = _complete_sanity_run_ids(out_df)
    print(
        f"Selected {len(runs_df)} sanity runs; "
        f"resuming {len(completed_run_ids)} complete runs."
    )

    for _, run in runs_df.iterrows():
        run_id = str(run["run_id"])
        if run_id in completed_run_ids:
            print(f"Skipping completed sanity run: {run_id}")
            continue

        run_rows: list[dict[str, Any]] = []
        dataset_id = str(run.get("dataset_id", "unknown"))
        protocol_id = str(run.get("protocol_id", "unknown"))
        config_id = str(run.get("config_id", "unknown"))
        model_name = str(run["model_name"])
        seed = int(run["seed"])

        manifest_path = _resolve_path(source_output_root, str(run["manifest"]))
        model_path = source_output_root / "artifacts" / "models" / f"{run_id}.joblib"
        preproc_path = source_output_root / "artifacts" / "preproc" / f"{run_id}.joblib"
        perm_ckpt_path = (
            source_output_root
            / "results"
            / "checkpoints"
            / "explanations"
            / run_id
            / "global_permutation.csv"
        )

        if not manifest_path.exists() or not model_path.exists() or not preproc_path.exists():
            continue

        manifest = read_table(manifest_path)
        merged = join_manifest_with_features(manifest, feature_view, manifest_id_col="sample_id", feature_id_col=id_col)
        train_df = merged[merged["role"] == "train"].copy()
        test_df = merged[merged["role"] == "test"].copy()
        if train_df.empty or test_df.empty:
            continue

        train_df = _cap_samples(train_df, label_col=label_col, max_samples=train_max_samples, seed=seed)
        sampled_test = _sample_per_class(test_df, label_col=label_col, n_per_class=n_per_class, seed=seed)
        if sampled_test.empty:
            continue

        preproc = joblib.load(preproc_path)
        model = joblib.load(model_path)

        x_train = preproc.transform(train_df[feature_cols])
        y_train = train_df[label_col].to_numpy()
        x_eval = preproc.transform(sampled_test[feature_cols])
        y_eval = sampled_test[label_col].to_numpy()

        if perm_ckpt_path.exists():
            perm_df = read_table(perm_ckpt_path)
            if {"feature", "importance"}.issubset(perm_df.columns):
                importances = (
                    perm_df.set_index("feature")
                    .reindex(feature_cols)
                    .fillna(0.0)["importance"]
                    .to_numpy(dtype=float)
                )
            else:
                importances = _safe_permutation(model, x_eval, y_eval, n_repeats=n_repeats, random_state=seed)
        else:
            importances = _safe_permutation(model, x_eval, y_eval, n_repeats=n_repeats, random_state=seed)

        if importances is None:
            continue

        # Baseline rows (original vs original).
        baseline = {
            "tko_at_10": 1.0,
            "spearman_rho": 1.0,
            "kendall_tau": 1.0,
            "mean_abs_ratio": 1.0,
        }
        for metric, value in baseline.items():
            run_rows.append(
                {
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "protocol_id": protocol_id,
                    "config_id": config_id,
                    "model_name": model_name,
                    "seed": seed,
                    "method": "permutation",
                    "randomization_type": "original",
                    "metric": metric,
                    "value": float(value),
                    "n_features": int(len(importances)),
                    "n_eval": int(len(sampled_test)),
                }
            )

        # Model-randomization surrogate: stratified dummy classifier.
        dummy = DummyClassifier(strategy="stratified", random_state=seed)
        dummy.fit(x_train, y_train)
        imp_model_rand = _safe_permutation(dummy, x_eval, y_eval, n_repeats=n_repeats, random_state=seed)
        if imp_model_rand is not None:
            m = _importance_metrics(importances, imp_model_rand)
            for metric, value in m.items():
                run_rows.append(
                    {
                        "run_id": run_id,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "config_id": config_id,
                        "model_name": model_name,
                        "seed": seed,
                        "method": "permutation",
                        "randomization_type": "model_random",
                        "metric": metric,
                        "value": float(value),
                        "n_features": int(len(importances)),
                        "n_eval": int(len(sampled_test)),
                    }
                )

        # Label-randomization: refit cloned model on shuffled labels.
        rng = np.random.default_rng(seed)
        y_shuffled = rng.permutation(y_train)
        imp_label_rand = None
        try:
            cloned = clone(model)
            cloned.fit(x_train, y_shuffled)
            imp_label_rand = _safe_permutation(cloned, x_eval, y_eval, n_repeats=n_repeats, random_state=seed)
        except Exception:
            imp_label_rand = None

        if imp_label_rand is not None:
            m = _importance_metrics(importances, imp_label_rand)
            for metric, value in m.items():
                run_rows.append(
                    {
                        "run_id": run_id,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "config_id": config_id,
                        "model_name": model_name,
                        "seed": seed,
                        "method": "permutation",
                        "randomization_type": "label_random",
                        "metric": metric,
                        "value": float(value),
                        "n_features": int(len(importances)),
                        "n_eval": int(len(sampled_test)),
                    }
                )

        out_df = _merge_sanity_rows(out_df, run_rows)
        _write_sanity_atomic(out_df, out_path)
        completed_run_ids = _complete_sanity_run_ids(out_df)
        print(
            f"Saved sanity run {run_id}; "
            f"{len(completed_run_ids)}/{len(selected_run_ids)} complete."
        )

    _write_sanity_atomic(out_df, out_path)
    completed_run_ids = _complete_sanity_run_ids(out_df)
    missing_run_ids = sorted(selected_run_ids.difference(completed_run_ids))
    if require_complete_coverage and missing_run_ids:
        raise RuntimeError(
            "Sanity checks are incomplete for selected runs: "
            f"{missing_run_ids[:5]}"
        )
    print(f"Saved sanity checks to {out_path}")


if __name__ == "__main__":
    main()
