#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import read_yaml


_TIME_COLUMN_CANDIDATES = [
    "timestamp",
    "TIME_FIRST",
    "time_first",
    "flow_start",
    "flow_start_ts",
    "start_time",
    "first_seen",
    "TIME",
    "TIME_LAST",
    "time_last",
]


def _resolve_out_path(output_root: Path, path_value: str) -> Path:
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (output_root / p).resolve()


def _resolve_repository_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_fixed_label_policy(config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    policy = config.get("label_policy", {}) or {}
    if str(policy.get("name", "")) != "reference-period-fixed-v1":
        raise ValueError(
            "apps_selection=FIXED requires label_policy.name=reference-period-fixed-v1"
        )
    manifest_path = _resolve_repository_path(str(policy["fixed_classes_manifest"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = str(policy.get("manifest_key", config["dataset_id"]))
    if key not in manifest:
        raise KeyError(f"Label-policy manifest has no entry {key!r}: {manifest_path}")
    entry = dict(manifest[key])
    known_apps = [str(value) for value in entry.get("known_apps", [])]
    if not known_apps or len(known_apps) != len(set(known_apps)):
        raise ValueError(f"Fixed class list for {key!r} is empty or contains duplicates")
    expected = int(policy.get("expected_classes", len(known_apps)))
    if len(known_apps) != expected:
        raise ValueError(
            f"Fixed class list for {key!r} contains {len(known_apps)} classes; expected {expected}"
        )
    digest = hashlib.sha256(("\n".join(known_apps) + "\n").encode("utf-8")).hexdigest()
    if digest != str(entry.get("sha256", "")):
        raise ValueError(f"Fixed class-list hash mismatch for {key!r}: {manifest_path}")
    if str(entry.get("reference_period")) != str(policy.get("reference_period")):
        raise ValueError(f"Reference-period mismatch for fixed class list {key!r}")
    entry["manifest_path"] = str(manifest_path)
    entry["computed_sha256"] = digest
    return known_apps, entry


def _build_dataset(dataset_id: str, *, data_root: str, size: str):
    from cesnet_datazoo.datasets import CESNET_QUIC22, CESNET_QUICEXT_25, CESNET_TLS_Year22

    registry = {
        "tls_year22": CESNET_TLS_Year22,
        "quicext25": CESNET_QUICEXT_25,
        "quic22": CESNET_QUIC22,
    }
    if dataset_id not in registry:
        raise ValueError(f"Unsupported dataset_id '{dataset_id}' for CESNET export")
    return registry[dataset_id](data_root=data_root, size=size)


def _suspected_h5_path(dataset_id: str, data_root: str, size: str) -> Path:
    stem_map = {
        "tls_year22": "CESNET-TLS-Year22",
        "quicext25": "CESNET-QUICEXT-25",
        "quic22": "CESNET-QUIC22",
    }
    stem = stem_map.get(dataset_id, dataset_id)
    size_norm = str(size).upper()
    if size_norm == "ORIG":
        filename = f"{stem}.h5"
    else:
        filename = f"{stem}-{size_norm}.h5"
    return (Path(data_root) / size_norm / filename).resolve()


def _pick_existing_col(df: pd.DataFrame, preferred: str, fallbacks: list[str]) -> str | None:
    if preferred in df.columns:
        return preferred
    for c in fallbacks:
        if c in df.columns:
            return c
    return None


def _label_column(df: pd.DataFrame, preferred: str) -> str:
    col = _pick_existing_col(df, preferred, ["app", "APP", "class", "Class", "label_id"])
    if col is None:
        raise ValueError("Could not infer label column from CESNET dataframe")
    return col


def _timestamp_column(df: pd.DataFrame, preferred: str) -> str | None:
    return _pick_existing_col(df, preferred, _TIME_COLUMN_CANDIDATES)


def _coerce_timestamp(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        finite = pd.to_numeric(values, errors="coerce").dropna().abs()
        magnitude = float(finite.median()) if not finite.empty else 0.0
        if magnitude >= 1e17:
            unit = "ns"
        elif magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        elif magnitude >= 1e8:
            unit = "s"
        else:
            raise ValueError(
                "Numeric timestamp values do not resemble a supported Unix epoch unit"
            )
        converted = pd.to_datetime(values, unit=unit, errors="coerce", utc=True)
    else:
        converted = pd.to_datetime(values, errors="coerce", utc=True)
    return converted.dt.tz_convert(None)


def _prepare_period_frames(
    df: pd.DataFrame,
    *,
    period_name: str,
    id_col_out: str,
    label_col_out: str,
    period_col_out: str,
    time_col_out: str,
    label_col_in: str,
    time_col_in: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_ids = pd.Series(df.index, index=df.index).astype(str)
    sample_ids = period_name + "__" + base_ids

    index_df = pd.DataFrame(
        {
            id_col_out: sample_ids.values,
            label_col_out: df[label_col_in].values,
            period_col_out: period_name,
        }
    )
    if time_col_in is not None:
        index_df[time_col_out] = _coerce_timestamp(df[time_col_in]).to_numpy()
    else:
        index_df[time_col_out] = pd.NaT

    blocked = {
        id_col_out,
        label_col_out,
        period_col_out,
        time_col_out,
        label_col_in,
    }
    if time_col_in is not None:
        blocked.add(time_col_in)
    blocked.update(c for c in _TIME_COLUMN_CANDIDATES if c in df.columns)

    feature_cols = [c for c in df.columns if c not in blocked and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        raise ValueError(f"No numeric feature columns found for period '{period_name}'")

    feature_df = pd.DataFrame({id_col_out: sample_ids.values})
    for c in feature_cols:
        feature_df[c] = df[c].values
    return index_df, feature_df


def _to_app_selection(name: str):
    from cesnet_datazoo.config import AppSelection

    if name not in AppSelection.__members__:
        raise ValueError(f"Invalid AppSelection '{name}'")
    return AppSelection[name]


def export_from_dataset_config(
    *,
    dataset_config: Path,
    output_root: Path,
    periods: list[str] | None,
    size_override: str | None,
    overwrite: bool,
) -> tuple[Path, Path]:
    from cesnet_datazoo.config import DatasetConfig

    cfg = read_yaml(dataset_config)
    provider = str(cfg.get("provider", "")).lower()
    if provider != "cesnet-datazoo":
        raise ValueError("dataset_config provider must be 'cesnet-datazoo'")
    if "cesnet" not in cfg:
        raise ValueError("dataset_config missing 'cesnet' section")

    ces = cfg["cesnet"]
    dataset_id = str(cfg["dataset_id"])
    data_root = str(ces.get("data_root", "data/raw/cesnet"))
    size = str(size_override or ces.get("size", "S"))

    id_col = str(cfg.get("id_col", "sample_id"))
    label_col = str(cfg.get("label_col", "label"))
    period_col = str(cfg.get("period_col", "period"))
    time_col = str(cfg.get("time_col", "timestamp"))

    index_path = _resolve_out_path(output_root, str(cfg["index_path"]))
    feature_path = _resolve_out_path(output_root, str(cfg["feature_path"]))
    export_manifest_path = _resolve_out_path(
        output_root,
        str(cfg.get("export_manifest_path", index_path.parent / "export_manifest.json")),
    )
    if (index_path.exists() or feature_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Target files already exist. Use --overwrite to replace:\n- {index_path}\n- {feature_path}"
        )

    try:
        dataset = _build_dataset(dataset_id, data_root=data_root, size=size)
    except Exception as exc:
        msg = str(exc)
        is_hdf5_error = (
            exc.__class__.__name__ == "HDF5ExtError"
            or "HDF5" in msg
            or "H5Fopen" in msg
            or "Unable to open/create file" in msg
            or "truncated file" in msg
        )
        if is_hdf5_error:
            suspected = _suspected_h5_path(dataset_id, data_root, size)
            hint = ""
            if suspected.exists():
                hint = (
                    f"\nDetected existing HDF5 file: {suspected}\n"
                    "If this download was interrupted, delete it and retry:\n"
                    f"rm -f {suspected}"
                )
            raise RuntimeError(
                "CESNET dataset initialization failed with an HDF5/open-file error."
                " This is commonly caused by an interrupted partial download."
                f"{hint}"
            ) from exc
        raise
    all_periods = [str(p) for p in getattr(dataset, "time_periods", [])]
    cfg_periods_raw = ces.get("export_periods")
    cfg_periods = [str(p) for p in cfg_periods_raw] if isinstance(cfg_periods_raw, list) else []
    if periods:
        use_periods = periods
    elif cfg_periods:
        use_periods = cfg_periods
    else:
        use_periods = all_periods
    if not use_periods:
        raise RuntimeError("No periods available from dataset object")
    if len(use_periods) != len(set(use_periods)):
        raise ValueError(f"Requested periods contain duplicates: {use_periods}")

    missing = sorted(set(use_periods) - set(all_periods))
    if missing:
        raise ValueError(f"Requested periods not available: {missing}")
    expected_periods = [
        str(value) for value in (cfg.get("label_policy", {}) or {}).get("expected_periods", [])
    ]
    if expected_periods and not periods and use_periods != expected_periods:
        raise ValueError(
            "Configured export periods do not match label_policy.expected_periods: "
            f"export={use_periods}, expected={expected_periods}"
        )

    apps_selection_name = str(ces.get("apps_selection", "TOPX_KNOWN")).upper()
    apps_selection = _to_app_selection(apps_selection_name)
    apps_selection_topx = int(ces.get("apps_selection_topx", 50))
    use_packet_histograms = bool(ces.get("use_packet_histograms", True))
    use_tcp_features = bool(ces.get("use_tcp_features", False))
    return_other_fields = bool(ces.get("return_other_fields", True))

    # ALL_KNOWN does not accept apps_selection_topx — only pass it for TOPX_KNOWN
    selection_kwargs: dict[str, Any] = {}
    fixed_known_apps: list[str] = []
    fixed_policy_provenance: dict[str, Any] | None = None
    if apps_selection_name == "TOPX_KNOWN":
        selection_kwargs["apps_selection_topx"] = apps_selection_topx
    elif apps_selection_name == "FIXED":
        fixed_known_apps, fixed_policy_provenance = _load_fixed_label_policy(cfg)
        selection_kwargs["apps_selection_fixed_known"] = fixed_known_apps
        selection_kwargs["apps_selection_fixed_unknown"] = []

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError("pyarrow is required for streaming parquet export") from exc

    if overwrite:
        if index_path.exists():
            index_path.unlink()
        if feature_path.exists():
            feature_path.unlink()
        if export_manifest_path.exists():
            export_manifest_path.unlink()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    export_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    wrote_rows = 0
    first_index_chunk = True
    parquet_writer: Any | None = None
    canonical_feature_cols: list[str] | None = None
    canonical_target_names: list[str] | None = None
    period_row_counts: dict[str, int] = {}
    period_observed_label_counts: dict[str, int] = {}
    period_observed_labels: dict[str, list[int]] = {}
    non_null_timestamp_rows = 0
    warned_schema_mismatch = False

    try:
        for p in use_periods:
            dc = DatasetConfig(
                dataset,
                need_train_set=True,
                need_val_set=False,
                need_test_set=False,
                train_period_name=p,
                apps_selection=apps_selection,
                **selection_kwargs,
                min_train_samples_per_app=0 if apps_selection_name == "FIXED" else 1,
                use_packet_histograms=use_packet_histograms,
                use_tcp_features=use_tcp_features,
                return_other_fields=return_other_fields,
            )
            dataset.set_dataset_config_and_initialize(dc)
            period_target_names = [str(value) for value in dataset.class_info.target_names]
            if fixed_known_apps:
                period_known_apps = [str(value) for value in dataset.class_info.known_apps]
                if period_known_apps != sorted(fixed_known_apps):
                    raise RuntimeError(
                        f"DataZoo known-class list for period {p} does not match the frozen list"
                    )
                # DataZoo appends a reserved _unknown target in FIXED mode even
                # when no unknown applications are requested. It has no exported
                # rows and is not part of the closed-world canonical mapping.
                if (
                    period_target_names[: len(fixed_known_apps)] != sorted(fixed_known_apps)
                    or period_target_names[len(fixed_known_apps) :] not in ([], ["_unknown"])
                ):
                    raise RuntimeError(
                        f"Unexpected DataZoo target mapping for fixed-label period {p}"
                    )
                period_canonical_names = sorted(fixed_known_apps)
            else:
                period_canonical_names = period_target_names
            if canonical_target_names is None:
                canonical_target_names = period_canonical_names
            elif period_canonical_names != canonical_target_names:
                raise RuntimeError(
                    f"Encoded class mapping changed in period {p}; fixed-label export is invalid"
                )
            period_df = dataset.get_train_df()
            if period_df is None or period_df.empty:
                continue
            if not period_df.index.is_unique:
                raise RuntimeError(f"DataZoo dataframe index is not unique in period {p}")

            lbl_in = _label_column(period_df, preferred=label_col)
            ts_in = _timestamp_column(period_df, preferred=time_col)
            idx_part, feat_part = _prepare_period_frames(
                period_df,
                period_name=p,
                id_col_out=id_col,
                label_col_out=label_col,
                period_col_out=period_col,
                time_col_out=time_col,
                label_col_in=lbl_in,
                time_col_in=ts_in,
            )
            if idx_part.empty or feat_part.empty:
                continue
            numeric_labels = pd.to_numeric(idx_part[label_col], errors="coerce")
            if numeric_labels.isna().any():
                raise RuntimeError(f"Null or non-numeric labels found in period {p}")
            if (numeric_labels % 1 != 0).any():
                raise RuntimeError(f"Non-integer encoded labels found in period {p}")
            encoded_labels = numeric_labels.astype("int64")
            observed_labels = sorted(int(value) for value in encoded_labels.unique())
            expected_label_ids = set(range(len(canonical_target_names or [])))
            unexpected_labels = sorted(set(observed_labels) - expected_label_ids)
            if unexpected_labels:
                raise RuntimeError(
                    f"Out-of-policy encoded labels found in period {p}: {unexpected_labels}"
                )
            idx_part[label_col] = encoded_labels
            if fixed_known_apps and p == str(cfg["label_policy"]["reference_period"]):
                missing_reference_labels = sorted(expected_label_ids - set(observed_labels))
                if missing_reference_labels:
                    raise RuntimeError(
                        "Frozen reference period does not contain every canonical label: "
                        f"period={p}, missing={missing_reference_labels}"
                    )
            period_row_counts[p] = int(len(idx_part))
            period_observed_label_counts[p] = len(observed_labels)
            period_observed_labels[p] = observed_labels
            non_null_timestamp_rows += int(idx_part[time_col].notna().sum())

            if canonical_feature_cols is None:
                canonical_feature_cols = [c for c in feat_part.columns if c != id_col]
            else:
                current_feature_cols = [c for c in feat_part.columns if c != id_col]
                missing = [c for c in canonical_feature_cols if c not in current_feature_cols]
                extra = [c for c in current_feature_cols if c not in canonical_feature_cols]
                if (missing or extra) and not warned_schema_mismatch:
                    print(
                        "Warning: feature schema differs across periods; "
                        "aligning to first-period feature schema for streaming parquet export."
                    )
                    warned_schema_mismatch = True
                for c in missing:
                    feat_part[c] = pd.NA
                drop_cols = [c for c in extra if c in feat_part.columns]
                if drop_cols:
                    feat_part = feat_part.drop(columns=drop_cols)
                feat_part = feat_part[[id_col, *canonical_feature_cols]]

            # Stream index rows to CSV (append mode).
            idx_part.to_csv(index_path, index=False, mode="w" if first_index_chunk else "a", header=first_index_chunk)
            first_index_chunk = False

            # Stream feature rows into parquet row groups.
            table = pa.Table.from_pandas(feat_part, preserve_index=False)
            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(feature_path, table.schema)
            else:
                table = table.cast(parquet_writer.schema, safe=False)
            parquet_writer.write_table(table)
            wrote_rows += int(len(idx_part))
            del table, feat_part, idx_part, period_df
    finally:
        if parquet_writer is not None:
            parquet_writer.close()

    if wrote_rows <= 0:
        if index_path.exists():
            index_path.unlink()
        if feature_path.exists():
            feature_path.unlink()
        raise RuntimeError("Export produced no rows; verify period selection and dataset availability")

    # IDs are unique by construction: every period is unique, each DataZoo index
    # is unique, and the period prefix namespaces indices across periods. Avoid
    # reloading tens of millions of string IDs solely to re-prove this property.
    parquet_rows = int(pq.ParquetFile(feature_path).metadata.num_rows)
    if parquet_rows != wrote_rows:
        raise RuntimeError(
            f"Index/feature row-count mismatch: index={wrote_rows}, features={parquet_rows}"
        )
    if not index_path.exists() or index_path.stat().st_size <= 0:
        raise RuntimeError("Exported index file is missing or empty")

    try:
        datazoo_version = version("cesnet-datazoo")
    except PackageNotFoundError:
        datazoo_version = "unknown"
    database_path = Path(dataset.database_path).resolve()
    servicemap_path = Path(dataset.servicemap_path).resolve()
    export_manifest = {
        "dataset_id": dataset_id,
        "dataset_size": size,
        "cesnet_datazoo_version": datazoo_version,
        "apps_selection": apps_selection_name,
        "analysis_window_policy": cfg.get("analysis_window_policy", {}),
        "label_policy": cfg.get("label_policy", {}),
        "fixed_policy_provenance": fixed_policy_provenance,
        "source_data_provenance": {
            "database_path": str(database_path),
            "database_size_bytes": int(database_path.stat().st_size),
            "servicemap_path": str(servicemap_path),
            "servicemap_size_bytes": int(servicemap_path.stat().st_size),
            "servicemap_sha256": _sha256_file(servicemap_path),
        },
        "encoded_label_mapping": {
            str(index): class_name
            for index, class_name in enumerate(canonical_target_names or [])
        },
        "periods": use_periods,
        "period_row_counts": period_row_counts,
        "period_observed_label_counts": period_observed_label_counts,
        "period_observed_labels": period_observed_labels,
        "index_rows": int(wrote_rows),
        "feature_rows": parquet_rows,
        "non_null_timestamp_rows": int(non_null_timestamp_rows),
        "id_column": id_col,
        "label_column": label_col,
        "period_column": period_col,
        "timestamp_column": time_col,
        "feature_columns": canonical_feature_cols or [],
        "index_path": str(index_path),
        "feature_path": str(feature_path),
    }
    export_manifest_path.write_text(
        json.dumps(export_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return index_path, feature_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export CESNET DataZoo dataset to local tabular index/features files")
    parser.add_argument("--dataset-config", required=True, help="Path to dataset YAML (configs/datasets/*.yaml)")
    parser.add_argument("--output-root", default=".", help="Project root where relative paths are resolved")
    parser.add_argument(
        "--periods",
        default="",
        help="Comma-separated period list. Default: all available periods from dataset.time_periods",
    )
    parser.add_argument("--size", default="", help="Optional size override (e.g., XS, S)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing index/features files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    period_list = [p.strip() for p in args.periods.split(",") if p.strip()]
    periods = period_list if period_list else None
    dataset_cfg = Path(args.dataset_config).resolve()
    output_root = Path(args.output_root).resolve()
    size_override = args.size.strip() or None

    index_path, feature_path = export_from_dataset_config(
        dataset_config=dataset_cfg,
        output_root=output_root,
        periods=periods,
        size_override=size_override,
        overwrite=bool(args.overwrite),
    )
    print(f"Export complete:\n- {index_path}\n- {feature_path}")


if __name__ == "__main__":
    main()
