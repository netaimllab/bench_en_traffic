from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.common.config import ensure_dirs, read_yaml
from src.common.io import build_feature_lookup, get_configured_feature_columns, join_manifest_with_features, read_table, write_table
from src.features.preprocessor import TabularPreprocessor
from src.models.trainer import save_model, train_and_evaluate
from src.models.tuner import tune_model_with_optuna


def _load_model_configs(paths: list[str]) -> list[dict[str, Any]]:
    out = []
    model_ids: set[str] = set()
    for p in paths:
        cfg = read_yaml(p)
        model_family = str(cfg["model_name"])
        model_id = str(cfg.get("model_id", model_family))
        if model_id in model_ids:
            raise ValueError(f"Duplicate model_id {model_id!r} across model configs")
        model_ids.add(model_id)
        cfg["model_family"] = model_family
        cfg["model_id"] = model_id
        cfg["config_path"] = p
        out.append(cfg)
    return out


def _pick_feature_columns(df: pd.DataFrame, id_col: str, blocked: set[str]) -> list[str]:
    cols = []
    for c in df.columns:
        if c == id_col:
            continue
        if c in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    if not cols:
        raise ValueError("No numeric feature columns found")
    return cols


def _resolve_glob_pattern(output_root: Path, pattern: str) -> str:
    p = Path(pattern)
    if p.is_absolute():
        return str(p)
    return str((output_root / p).resolve())


def _is_hpo_reference_split(protocol_id: str, config_id: str) -> bool:
    return protocol_id == "S1_in_time" and "primary" in config_id.lower()


def _is_allowed_manifest(
    *,
    protocol_id: str,
    config_id: str,
    allowed_protocols: set[str] | None,
    allowed_config_ids: set[str] | None,
) -> bool:
    if allowed_protocols and protocol_id not in allowed_protocols:
        return False
    if allowed_config_ids and config_id not in allowed_config_ids:
        return False
    return True


def _upsert_by_run_id(rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    run_id = str(row.get("run_id", ""))
    for i, existing in enumerate(rows):
        if str(existing.get("run_id", "")) == run_id:
            rows[i] = row
            return
    rows.append(row)


def _cap_samples(df: pd.DataFrame, *, label_col: str, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df
    # Prefer stratified downsampling; fallback to unstratified when classes are too sparse.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model training/evaluation on generated manifests")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    dataset_cfg = read_yaml(exp_cfg["dataset_config"])

    id_col = dataset_cfg.get("id_col", "sample_id")
    label_col = dataset_cfg.get("label_col", "label")

    feature_df = read_table(dataset_cfg["feature_path"])
    feature_cols = get_configured_feature_columns(feature_df, dataset_cfg)
    feature_view = build_feature_lookup(feature_df, id_col=id_col, feature_cols=feature_cols)

    out_root = Path(exp_cfg.get("output_root", ".")).resolve()
    manifest_glob = exp_cfg.get("manifest_glob", f"splits/{dataset_cfg['dataset_id']}/**/*.csv")
    manifests = sorted(glob.glob(_resolve_glob_pattern(out_root, manifest_glob), recursive=True))
    if not manifests:
        raise FileNotFoundError(f"No manifest files found by pattern: {manifest_glob}")
    allowed_protocols_raw = exp_cfg.get("protocol_ids")
    allowed_protocols = set(str(p) for p in allowed_protocols_raw) if allowed_protocols_raw else None
    allowed_config_ids_raw = exp_cfg.get("allowed_config_ids")
    allowed_config_ids = set(str(c) for c in allowed_config_ids_raw) if allowed_config_ids_raw else None
    allowed_split_seeds_raw = exp_cfg.get("seed_list")
    allowed_split_seeds = set(int(s) for s in allowed_split_seeds_raw) if allowed_split_seeds_raw else None
    model_seed_list_raw = exp_cfg.get("model_seed_list")
    allowed_model_seeds = set(int(s) for s in model_seed_list_raw) if model_seed_list_raw else None

    model_cfgs = _load_model_configs(exp_cfg["model_configs"])
    metrics_path = out_root / "results" / "tables" / "predictive_metrics.csv"
    ensure_dirs(metrics_path.parent, out_root / "artifacts" / "models", out_root / "artifacts" / "preproc")
    hpo_ref_manifest_by_dataset: dict[str, str] = {}
    hpo_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for manifest_path in manifests:
        manifest = read_table(manifest_path)
        dataset_id = str(manifest["dataset_id"].iloc[0]) if "dataset_id" in manifest.columns else str(dataset_cfg["dataset_id"])
        protocol_id = str(manifest["protocol_id"].iloc[0]) if "protocol_id" in manifest.columns else "unknown"
        config_id = str(manifest["config_id"].iloc[0]) if "config_id" in manifest.columns else Path(manifest_path).stem
        if not _is_allowed_manifest(
            protocol_id=protocol_id,
            config_id=config_id,
            allowed_protocols=allowed_protocols,
            allowed_config_ids=allowed_config_ids,
        ):
            continue
        if _is_hpo_reference_split(protocol_id, config_id) and dataset_id not in hpo_ref_manifest_by_dataset:
            hpo_ref_manifest_by_dataset[dataset_id] = manifest_path

    if not hpo_ref_manifest_by_dataset and any(bool(cfg.get("hpo", {}).get("enabled", False)) for cfg in model_cfgs):
        raise ValueError(
            "HPO is enabled, but no S1 primary manifest matched current protocol/config filters. "
            "Check allowed_config_ids/protocol_ids."
        )

    all_rows: list[dict[str, Any]] = []
    existing_run_ids: set[str] = set()
    if metrics_path.exists():
        existing_df = read_table(metrics_path)
        if not existing_df.empty and "dataset_id" in existing_df.columns:
            existing_df = existing_df[existing_df["dataset_id"].astype(str) == str(dataset_cfg["dataset_id"])].copy()
        if not existing_df.empty and allowed_protocols and "protocol_id" in existing_df.columns:
            existing_df = existing_df[existing_df["protocol_id"].astype(str).isin(allowed_protocols)].copy()
        if not existing_df.empty and allowed_config_ids and "config_id" in existing_df.columns:
            existing_df = existing_df[existing_df["config_id"].astype(str).isin(allowed_config_ids)].copy()
        if not existing_df.empty and allowed_model_seeds and "seed" in existing_df.columns:
            existing_df = existing_df[existing_df["seed"].astype(int).isin(allowed_model_seeds)].copy()
        if not existing_df.empty and not allowed_model_seeds and allowed_split_seeds and "seed" in existing_df.columns:
            existing_df = existing_df[existing_df["seed"].astype(int).isin(allowed_split_seeds)].copy()
        if not existing_df.empty and "run_id" in existing_df.columns:
            all_rows = existing_df.to_dict(orient="records")
            existing_run_ids = set(existing_df["run_id"].astype(str))

    for manifest_path in manifests:
        manifest = read_table(manifest_path)
        split_id = Path(manifest_path).stem
        dataset_id = str(manifest["dataset_id"].iloc[0]) if "dataset_id" in manifest.columns else str(dataset_cfg["dataset_id"])
        protocol_id = str(manifest["protocol_id"].iloc[0]) if "protocol_id" in manifest.columns else "unknown"
        config_id = str(manifest["config_id"].iloc[0]) if "config_id" in manifest.columns else split_id
        if not _is_allowed_manifest(
            protocol_id=protocol_id,
            config_id=config_id,
            allowed_protocols=allowed_protocols,
            allowed_config_ids=allowed_config_ids,
        ):
            continue
        if allowed_split_seeds and "seed" in manifest.columns:
            manifest = manifest[manifest["seed"].astype(int).isin(allowed_split_seeds)].copy()
            if manifest.empty:
                continue

        joined = join_manifest_with_features(manifest, feature_view, manifest_id_col="sample_id", feature_id_col=id_col)
        if joined.empty:
            raise ValueError(f"Joined split has no rows: {manifest_path}")

        train_df = joined[joined["role"] == "train"]
        test_df = joined[joined["role"] == "test"]
        val_df = joined[joined["role"] == "val"]
        if train_df.empty or test_df.empty or val_df.empty:
            raise ValueError(f"Split has empty train/val/test rows: {manifest_path}")

        # Stratified subsampling of train/val/test for memory-constrained servers.
        # Full manifests are preserved; only in-memory training/eval tables are capped.
        max_train = int(exp_cfg.get("max_train_samples", 0))
        max_test = int(exp_cfg.get("max_test_samples", 0))
        max_val = int(exp_cfg.get("max_val_samples", 0))
        split_seed = int(manifest["seed"].iloc[0]) if "seed" in manifest.columns else 42
        train_df = _cap_samples(train_df, label_col=label_col, max_samples=max_train, seed=split_seed)
        val_df = _cap_samples(val_df, label_col=label_col, max_samples=max_val, seed=split_seed)
        test_df = _cap_samples(test_df, label_col=label_col, max_samples=max_test, seed=split_seed)

        y_train = train_df[label_col].to_numpy()
        y_test = test_df[label_col].to_numpy()

        for model_cfg in model_cfgs:
            model_family = str(model_cfg["model_family"])
            model_name = str(model_cfg["model_id"])
            # Keep training aligned with split manifests by default:
            # each manifest is generated for one split seed.
            seeds = sorted(set(int(s) for s in manifest["seed"].unique()))
            if exp_cfg.get("model_seed_list"):
                seeds = [int(s) for s in exp_cfg["model_seed_list"]]
            elif allowed_split_seeds:
                seeds = [s for s in seeds if s in allowed_split_seeds]

            for seed in seeds:
                run_id = f"{dataset_id}_{split_id}_{model_name}_{seed}"
                model_path = out_root / "artifacts" / "models" / f"{run_id}.joblib"
                pre_path = out_root / "artifacts" / "preproc" / f"{run_id}.joblib"
                if run_id in existing_run_ids and model_path.exists() and pre_path.exists():
                    continue
                scale = bool(model_cfg.get("scale", False))
                pre = TabularPreprocessor(scale=scale)
                x_train = pre.fit_transform(train_df[feature_cols])
                x_test = pre.transform(test_df[feature_cols])
                x_val = pre.transform(val_df[feature_cols])
                y_val = val_df[label_col].to_numpy()

                params = dict(model_cfg.get("fixed_params", {}))
                hpo_cfg = model_cfg.get("hpo", {})
                if bool(hpo_cfg.get("enabled", False)):
                    cache_key = (dataset_id, model_name)
                    if cache_key not in hpo_cache:
                        ref_manifest_path = hpo_ref_manifest_by_dataset.get(dataset_id)
                        if ref_manifest_path is None:
                            raise ValueError(
                                f"HPO enabled for dataset '{dataset_id}', but no S1-primary manifest was found. "
                                "Generate splits containing S1 primary configuration first."
                            )
                        ref_manifest = read_table(ref_manifest_path)
                        ref_joined = join_manifest_with_features(
                            ref_manifest,
                            feature_view,
                            manifest_id_col="sample_id",
                            feature_id_col=id_col,
                        )
                        ref_train = ref_joined[ref_joined["role"] == "train"]
                        ref_val = ref_joined[ref_joined["role"] == "val"]
                        if ref_train.empty or ref_val.empty:
                            raise ValueError(f"Reference HPO split has empty train/val rows: {ref_manifest_path}")

                        ref_pre = TabularPreprocessor(scale=scale)
                        x_ref_train = ref_pre.fit_transform(ref_train[feature_cols])
                        x_ref_val = ref_pre.transform(ref_val[feature_cols])
                        y_ref_train = ref_train[label_col].to_numpy()
                        y_ref_val = ref_val[label_col].to_numpy()
                        ref_seed = int(ref_manifest["seed"].iloc[0]) if "seed" in ref_manifest.columns else int(seed)

                        best = tune_model_with_optuna(
                            model_name=model_family,
                            search_space=hpo_cfg["search_space"],
                            x_train=x_ref_train,
                            y_train=y_ref_train,
                            x_val=x_ref_val,
                            y_val=y_ref_val,
                            seed=ref_seed,
                            n_trials=int(hpo_cfg.get("n_trials", 20)),
                        )
                        hpo_cache[cache_key] = best
                        best_params_path = out_root / "artifacts" / "models" / f"{dataset_id}_{model_name}_best_params.yaml"
                        best_params_path.parent.mkdir(parents=True, exist_ok=True)
                        with best_params_path.open("w", encoding="utf-8") as f:
                            yaml.safe_dump(best, f, sort_keys=True)
                    best = hpo_cache[cache_key]
                    params.update(best)

                model, result, _, _ = train_and_evaluate(
                    model_name=model_family,
                    model_params=params,
                    x_train=x_train,
                    y_train=y_train,
                    x_test=x_test,
                    y_test=y_test,
                    seed=int(seed),
                    x_val=x_val,
                    y_val=y_val,
                )

                save_model(model, model_path)
                pre.save(pre_path)

                row = {
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "protocol_id": protocol_id,
                    "config_id": config_id,
                    "manifest": manifest_path,
                    "model_name": model_name,
                    "model_family": model_family,
                    "seed": int(seed),
                    "n_train": int(len(train_df)),
                    "n_val": int(len(val_df)),
                    "n_test": int(len(test_df)),
                }
                row.update(result.metrics)
                for attr_name in ("best_epoch_", "epochs_trained_", "best_val_loss_", "device_used_"):
                    if hasattr(model, attr_name):
                        row[attr_name.removesuffix("_")] = getattr(model, attr_name)
                _upsert_by_run_id(all_rows, row)
                existing_run_ids.add(run_id)

                # Checkpoint after each completed run to support resume after OOM/interrupts.
                out_df_ckpt = pd.DataFrame(all_rows).sort_values(["manifest", "model_name", "seed"])
                write_table(out_df_ckpt, metrics_path)

    out_df = pd.DataFrame(all_rows).sort_values(["manifest", "model_name", "seed"]) if all_rows else pd.DataFrame()
    write_table(out_df, metrics_path)

    in_time_path = out_root / "results" / "tables" / "in_time_performance.csv"
    temporal_path = out_root / "results" / "tables" / "temporal_performance.csv"
    if "protocol_id" in out_df.columns:
        write_table(out_df[out_df["protocol_id"] == "S1_in_time"].copy(), in_time_path)
        write_table(out_df[out_df["protocol_id"] != "S1_in_time"].copy(), temporal_path)
    else:
        write_table(pd.DataFrame(), in_time_path)
        write_table(pd.DataFrame(), temporal_path)
    print(f"Saved predictive metrics to {metrics_path}")


if __name__ == "__main__":
    main()
