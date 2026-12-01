from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import ensure_dirs, read_yaml
from src.common.io import build_feature_lookup, get_configured_feature_columns, join_manifest_with_features, read_table, write_table
from src.data.drift import compute_feature_drift, feature_category


def _resolve_glob_pattern(output_root: Path, pattern: str) -> str:
    p = Path(pattern)
    if p.is_absolute():
        return str(p)
    return str((output_root / p).resolve())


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


def _cap_rows(df: pd.DataFrame, *, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df
    return df.sample(n=max_samples, random_state=int(seed), replace=False).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute feature drift across split train/test partitions")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    dataset_cfg = read_yaml(exp_cfg["dataset_config"])

    id_col = dataset_cfg.get("id_col", "sample_id")
    label_col = dataset_cfg.get("label_col", "label")

    feature_df = read_table(dataset_cfg["feature_path"])
    feature_cols = get_configured_feature_columns(feature_df, dataset_cfg)
    feature_view = build_feature_lookup(feature_df, id_col=id_col, feature_cols=feature_cols)

    output_root = Path(exp_cfg.get("output_root", ".")).resolve()
    manifest_glob = exp_cfg.get("manifest_glob", f"splits/{dataset_cfg['dataset_id']}/**/*.csv")
    manifests = sorted(glob.glob(_resolve_glob_pattern(output_root, manifest_glob), recursive=True))
    if not manifests:
        raise FileNotFoundError(f"No manifest files found by pattern: {manifest_glob}")
    allowed_protocols_raw = exp_cfg.get("protocol_ids")
    allowed_protocols = set(str(p) for p in allowed_protocols_raw) if allowed_protocols_raw else None
    allowed_config_ids_raw = exp_cfg.get("allowed_config_ids")
    allowed_config_ids = set(str(c) for c in allowed_config_ids_raw) if allowed_config_ids_raw else None
    allowed_split_seeds_raw = exp_cfg.get("seed_list")
    allowed_split_seeds = set(int(s) for s in allowed_split_seeds_raw) if allowed_split_seeds_raw else None
    drift_cfg = exp_cfg.get("drift", {})
    max_samples_per_role = int(drift_cfg.get("max_samples_per_role", 0))
    class_min_samples = int(drift_cfg.get("class_min_samples", 100))
    class_max_samples = int(drift_cfg.get("class_max_samples_per_role", 5000))

    rows = []
    mmd_rows = []
    class_rows = []
    class_summary_rows = []
    for manifest_path in manifests:
        mdf = read_table(manifest_path)
        if allowed_split_seeds and "seed" in mdf.columns:
            mdf = mdf[mdf["seed"].astype(int).isin(allowed_split_seeds)].copy()
            if mdf.empty:
                continue
        protocol_id = str(mdf["protocol_id"].iloc[0]) if "protocol_id" in mdf.columns else "unknown"
        config_id = str(mdf["config_id"].iloc[0]) if "config_id" in mdf.columns else Path(manifest_path).stem
        if not _is_allowed_manifest(
            protocol_id=protocol_id,
            config_id=config_id,
            allowed_protocols=allowed_protocols,
            allowed_config_ids=allowed_config_ids,
        ):
            continue
        merged = join_manifest_with_features(mdf, feature_view, manifest_id_col="sample_id", feature_id_col=id_col)
        train_df = merged[merged["role"] == "train"]
        test_df = merged[merged["role"] == "test"]
        if train_df.empty or test_df.empty:
            continue
        split_seed = int(mdf["seed"].iloc[0]) if "seed" in mdf.columns else 42
        train_df = _cap_samples(train_df, label_col=label_col, max_samples=max_samples_per_role, seed=split_seed)
        test_df = _cap_samples(test_df, label_col=label_col, max_samples=max_samples_per_role, seed=split_seed)

        drift_df, mmd_val = compute_feature_drift(train_df, test_df, feature_cols)
        drift_df.insert(0, "seed", split_seed)
        drift_df.insert(0, "config_id", config_id)
        drift_df.insert(0, "protocol_id", protocol_id)
        drift_df.insert(0, "dataset_id", str(dataset_cfg["dataset_id"]))
        drift_df.insert(0, "manifest", str(manifest_path))
        drift_df["feature_category"] = drift_df["feature"].map(feature_category)
        rows.append(drift_df)
        mmd_rows.append(
            {
                "manifest": str(manifest_path),
                "dataset_id": str(dataset_cfg["dataset_id"]),
                "protocol_id": protocol_id,
                "config_id": config_id,
                "seed": split_seed,
                "mmd_rbf": float(mmd_val),
            }
        )

        train_classes = set(train_df[label_col].dropna().tolist())
        test_classes = set(test_df[label_col].dropna().tolist())
        for class_id in sorted(train_classes.intersection(test_classes), key=str):
            class_train_all = train_df[train_df[label_col] == class_id]
            class_test_all = test_df[test_df[label_col] == class_id]
            if min(len(class_train_all), len(class_test_all)) < class_min_samples:
                continue
            class_seed = split_seed + int(class_id) if isinstance(class_id, (int, float)) else split_seed
            class_train = _cap_rows(
                class_train_all,
                max_samples=class_max_samples,
                seed=class_seed,
            )
            class_test = _cap_rows(
                class_test_all,
                max_samples=class_max_samples,
                seed=class_seed + 1,
            )
            class_drift, _ = compute_feature_drift(
                class_train,
                class_test,
                feature_cols,
                compute_multivariate_mmd=False,
            )
            class_drift.insert(0, "n_test_used", len(class_test))
            class_drift.insert(0, "n_train_used", len(class_train))
            class_drift.insert(0, "n_test_available", len(class_test_all))
            class_drift.insert(0, "n_train_available", len(class_train_all))
            class_drift.insert(0, "class_id", class_id)
            class_drift.insert(0, "seed", split_seed)
            class_drift.insert(0, "config_id", config_id)
            class_drift.insert(0, "protocol_id", protocol_id)
            class_drift.insert(0, "dataset_id", str(dataset_cfg["dataset_id"]))
            class_drift.insert(0, "manifest", str(manifest_path))
            class_drift["feature_category"] = class_drift["feature"].map(feature_category)
            class_rows.append(class_drift)

            finite_psi = class_drift.dropna(subset=["psi"])
            if finite_psi.empty:
                top_feature = ""
                top_feature_psi = float("nan")
            else:
                top_row = finite_psi.loc[finite_psi["psi"].idxmax()]
                top_feature = str(top_row["feature"])
                top_feature_psi = float(top_row["psi"])
            class_summary_rows.append(
                {
                    "manifest": str(manifest_path),
                    "dataset_id": str(dataset_cfg["dataset_id"]),
                    "protocol_id": protocol_id,
                    "config_id": config_id,
                    "seed": split_seed,
                    "class_id": class_id,
                    "n_train_available": len(class_train_all),
                    "n_test_available": len(class_test_all),
                    "n_train_used": len(class_train),
                    "n_test_used": len(class_test),
                    "mean_psi": float(class_drift["psi"].mean()),
                    "max_psi": float(class_drift["psi"].max()),
                    "mean_wasserstein": float(class_drift["wasserstein"].mean()),
                    "top_feature_by_psi": top_feature,
                    "top_feature_psi": top_feature_psi,
                }
            )

    out_df = pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()
    out_path = output_root / "results" / "tables" / "feature_drift.csv"
    ensure_dirs(out_path.parent)
    write_table(out_df, out_path)

    # Save multivariate MMD per manifest
    mmd_df = pd.DataFrame(mmd_rows)
    mmd_path = output_root / "results" / "tables" / "multivariate_mmd.csv"
    write_table(mmd_df, mmd_path)
    class_drift_path = output_root / "results" / "tables" / "class_feature_drift.csv"
    class_drift_df = (
        pd.concat(class_rows, axis=0, ignore_index=True) if class_rows else pd.DataFrame()
    )
    write_table(class_drift_df, class_drift_path)
    class_summary_path = (
        output_root / "results" / "tables" / "class_feature_drift_summary.csv"
    )
    write_table(pd.DataFrame(class_summary_rows), class_summary_path)
    print(
        f"Saved global drift to {out_path}, class-conditional drift to "
        f"{class_drift_path}, and MMD to {mmd_path}"
    )


if __name__ == "__main__":
    main()
