from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.common.config import ensure_dirs, read_yaml
from src.common.io import read_table, write_table
from src.data.loader import load_dataset_spec
from src.data.validator import compute_class_temporal_map


@dataclass
class SplitSpec:
    protocol_id: str
    config_id: str
    train_periods: list[str]
    val_periods: list[str]
    test_periods: list[str]
    is_in_time: bool
    train_frac: float = 0.6
    val_frac: float = 0.2
    test_frac: float = 0.2


def _safe_stratified_split(
    df: pd.DataFrame,
    *,
    label_col: str,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df.copy(), df.copy()

    y = df[label_col]
    try:
        left_idx, right_idx = train_test_split(
            df.index,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
    except ValueError:
        left_idx, right_idx = train_test_split(
            df.index,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )
    return df.loc[left_idx].copy(), df.loc[right_idx].copy()


def _build_split_specs(
    protocol_cfg: dict[str, Any],
    protocol_id: str,
    dataset_key: str,
    variant: str,
    allowed_config_ids: set[str] | None = None,
) -> list[SplitSpec]:
    if protocol_id not in protocol_cfg:
        raise ValueError(f"Protocol '{protocol_id}' is not present in protocol config")

    section = protocol_cfg[protocol_id]
    if dataset_key not in section:
        raise ValueError(f"Dataset key '{dataset_key}' is not available under protocol '{protocol_id}'")

    dataset_section = section[dataset_key]
    configs: list[dict[str, Any]]
    if "configurations" in dataset_section:
        configs = list(dataset_section["configurations"])
    else:
        variant_key = "clean" if variant.upper() == "CLEAN" else "full"
        if variant_key not in dataset_section or "configurations" not in dataset_section[variant_key]:
            raise ValueError(
                f"Could not locate configurations for protocol '{protocol_id}', dataset '{dataset_key}', "
                f"variant '{variant}'."
            )
        configs = list(dataset_section[variant_key]["configurations"])

    specs: list[SplitSpec] = []
    for conf in configs:
        if variant.upper() == "CLEAN" and bool(conf.get("crosses_week10", False)):
            continue

        config_id = str(conf["config_id"])
        if allowed_config_ids is not None and config_id not in allowed_config_ids:
            continue

        if protocol_id == "S1_in_time":
            role_cfg = conf["roles"]
            source_period = str(role_cfg["train"]["source"])
            specs.append(
                SplitSpec(
                    protocol_id=protocol_id,
                    config_id=config_id,
                    train_periods=[source_period],
                    val_periods=[source_period],
                    test_periods=[source_period],
                    is_in_time=True,
                    train_frac=float(role_cfg["train"]["fraction"]),
                    val_frac=float(role_cfg["val"]["fraction"]),
                    test_frac=float(role_cfg["test"]["fraction"]),
                )
            )
        else:
            train_periods = [str(p) for p in conf.get("train_periods", [])]
            val_period = str(conf["val_period"])
            test_period = str(conf["test_period"])
            specs.append(
                SplitSpec(
                    protocol_id=protocol_id,
                    config_id=config_id,
                    train_periods=train_periods,
                    val_periods=[val_period],
                    test_periods=[test_period],
                    is_in_time=False,
                )
            )
    return specs


def _build_manifest(
    index_df: pd.DataFrame,
    *,
    spec: SplitSpec,
    seed: int,
    id_col: str,
    label_col: str,
    period_col: str,
    time_col: str,
    dataset_id: str,
) -> pd.DataFrame:
    if spec.is_in_time:
        period = spec.train_periods[0]
        base = index_df[index_df[period_col] == period].copy()
        ts = pd.to_datetime(base[time_col], errors="coerce")
        date_series = ts.dt.normalize()
        unique_dates = np.array(sorted(pd.Series(date_series.dropna().unique())))

        if len(unique_dates) >= 3:
            n_dates = len(unique_dates)
            train_cut = max(1, int(np.floor(spec.train_frac * n_dates)))
            val_cut = int(np.floor((spec.train_frac + spec.val_frac) * n_dates))
            val_cut = max(train_cut + 1, val_cut)
            val_cut = min(val_cut, n_dates - 1)

            train_dates = set(unique_dates[:train_cut])
            val_dates = set(unique_dates[train_cut:val_cut])
            test_dates = set(unique_dates[val_cut:])

            if not val_dates or not test_dates:
                train, rem = _safe_stratified_split(base, label_col=label_col, test_size=1.0 - spec.train_frac, seed=seed)
                val_share = spec.val_frac / (spec.val_frac + spec.test_frac)
                val, test = _safe_stratified_split(rem, label_col=label_col, test_size=1.0 - val_share, seed=seed)
            else:
                train = base[date_series.isin(train_dates)].copy()
                val = base[date_series.isin(val_dates)].copy()
                test = base[date_series.isin(test_dates)].copy()
                # Guardrail for tiny datasets: preserve date blocks when possible, but
                # fallback to stratified row-level split if train loses class coverage.
                if train[label_col].nunique(dropna=False) < 2:
                    train, rem = _safe_stratified_split(base, label_col=label_col, test_size=1.0 - spec.train_frac, seed=seed)
                    val_share = spec.val_frac / (spec.val_frac + spec.test_frac)
                    val, test = _safe_stratified_split(rem, label_col=label_col, test_size=1.0 - val_share, seed=seed)
        else:
            train, rem = _safe_stratified_split(base, label_col=label_col, test_size=1.0 - spec.train_frac, seed=seed)
            val_share = spec.val_frac / (spec.val_frac + spec.test_frac)
            val, test = _safe_stratified_split(rem, label_col=label_col, test_size=1.0 - val_share, seed=seed)
    else:
        train = index_df[index_df[period_col].isin(spec.train_periods)].copy()
        val = index_df[index_df[period_col].isin(spec.val_periods)].copy()
        test = index_df[index_df[period_col].isin(spec.test_periods)].copy()

    manifests = []
    for role, frame in [("train", train), ("val", val), ("test", test)]:
        tmp = frame[[id_col, label_col, period_col, time_col]].copy()
        tmp.insert(0, "role", role)
        tmp.insert(0, "seed", seed)
        tmp.insert(0, "config_id", spec.config_id)
        tmp.insert(0, "protocol_id", spec.protocol_id)
        tmp.insert(0, "dataset_id", dataset_id)
        manifests.append(tmp)

    return pd.concat(manifests, axis=0, ignore_index=True)


def _has_all_roles(manifest: pd.DataFrame) -> bool:
    by_role = manifest.groupby("role").size().to_dict()
    return int(by_role.get("train", 0)) > 0 and int(by_role.get("val", 0)) > 0 and int(by_role.get("test", 0)) > 0


def _purge_temporal_boundary_overlaps(
    manifest: pd.DataFrame,
    *,
    time_col: str,
    is_in_time: bool,
    max_overlap_seconds: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    """Remove bounded boundary overlaps from both adjacent forward-time roles.

    Provider periods may use inclusive endpoints or overlap briefly. A symmetric
    purge preserves strict train < val < test ordering without assigning
    contemporaneous observations to different temporal roles. Overlaps larger
    than the declared tolerance remain hard failures.
    """
    if max_overlap_seconds < 0:
        raise ValueError("max_overlap_seconds must be non-negative")
    empty_counts = {"train": 0, "val": 0, "test": 0}
    if is_in_time:
        return manifest.copy(), [], empty_counts

    cleaned = manifest.copy()
    timestamps = pd.to_datetime(cleaned[time_col], errors="coerce", utc=True)
    if timestamps.isna().any():
        return cleaned, [], empty_counts

    exclusion_rows: list[dict[str, Any]] = []
    removed_by_role = empty_counts.copy()
    for left_role, right_role in (("train", "val"), ("val", "test")):
        left_mask = cleaned["role"].eq(left_role)
        right_mask = cleaned["role"].eq(right_role)
        left_max = timestamps[left_mask].max()
        right_min = timestamps[right_mask].min()
        if pd.isna(left_max) or pd.isna(right_min):
            continue
        if left_max < right_min:
            continue

        overlap_seconds = float((left_max - right_min).total_seconds())
        if overlap_seconds > max_overlap_seconds:
            raise ValueError(
                "Temporal ordering violation exceeds the declared boundary-overlap "
                f"tolerance ({overlap_seconds:.6f}s > {max_overlap_seconds:.6f}s): "
                f"max({left_role})={left_max.isoformat()} exceeds "
                f"min({right_role})={right_min.isoformat()}"
            )

        boundary_start = right_min
        boundary_end = left_max
        purge_mask = (
            (left_mask & timestamps.ge(boundary_start))
            | (right_mask & timestamps.le(boundary_end))
        )
        purged = cleaned.loc[purge_mask]
        reason = (
            "tied_temporal_boundary_embargo"
            if overlap_seconds == 0.0
            else "overlapping_temporal_boundary_embargo"
        )
        for (role, label), count in purged.groupby(["role", "label"], dropna=False).size().items():
            exclusion_rows.append(
                {
                    "dataset_id": str(cleaned["dataset_id"].iloc[0]),
                    "protocol_id": str(cleaned["protocol_id"].iloc[0]),
                    "config_id": str(cleaned["config_id"].iloc[0]),
                    "seed": int(cleaned["seed"].iloc[0]),
                    "role": str(role),
                    "class_id": label,
                    "n_samples": int(count),
                    "threshold": float(max_overlap_seconds),
                    "reason": reason,
                    "boundary_timestamp": boundary_start.isoformat(),
                    "boundary_start_timestamp": boundary_start.isoformat(),
                    "boundary_end_timestamp": boundary_end.isoformat(),
                    "boundary_overlap_seconds": overlap_seconds,
                }
            )
            removed_by_role[str(role)] += int(count)

        cleaned = cleaned.loc[~purge_mask].copy()
        timestamps = timestamps.loc[~purge_mask]

    return cleaned.reset_index(drop=True), exclusion_rows, removed_by_role


def _cap_manifest_roles(
    manifest: pd.DataFrame,
    *,
    role_caps: dict[str, int] | None,
    label_col: str,
    seed: int,
    min_per_class: int = 0,
) -> pd.DataFrame:
    """Deterministically cap manifest roles with stratified sampling.

    Caps are optional and are applied after leakage-safe temporal roles have
    been assigned. Consequently, date-block and forward-time boundaries remain
    unchanged. This moves the experiment's declared sample caps upstream so
    downstream joins do not materialize millions of rows that will be discarded.
    """
    if not role_caps:
        return manifest
    unknown_roles = sorted(set(role_caps).difference({"train", "val", "test"}))
    if unknown_roles:
        raise ValueError(f"Unknown manifest_role_caps keys: {unknown_roles}")
    if int(min_per_class) < 0:
        raise ValueError("manifest_min_per_class must be non-negative")

    role_seed_offset = {"train": 0, "val": 1, "test": 2}
    capped_frames: list[pd.DataFrame] = []
    for role in ("train", "val", "test"):
        frame = manifest[manifest["role"] == role].copy()
        cap = int(role_caps.get(role, 0))
        if cap < 0:
            raise ValueError(f"manifest_role_caps.{role} must be non-negative")
        if cap == 0 or len(frame) <= cap:
            capped_frames.append(frame)
            continue
        reserved: list[int] = []
        if min_per_class > 0:
            rng = np.random.default_rng(int(seed) + role_seed_offset[role])
            for _, class_frame in frame.groupby(label_col, sort=True, dropna=False):
                take = min(int(min_per_class), len(class_frame))
                reserved.extend(
                    int(value)
                    for value in rng.choice(
                        class_frame.index.to_numpy(), size=take, replace=False
                    )
                )
            if len(reserved) > cap:
                raise ValueError(
                    f"manifest role {role!r} cap={cap} cannot reserve "
                    f"min_per_class={min_per_class} across available classes"
                )
        remaining_needed = cap - len(reserved)
        if remaining_needed == 0:
            capped_frames.append(frame.loc[sorted(reserved)].copy())
            continue
        remainder = frame.drop(index=reserved)
        try:
            selected, _ = train_test_split(
                remainder.index,
                train_size=remaining_needed,
                random_state=int(seed) + role_seed_offset[role],
                stratify=remainder[label_col],
            )
        except ValueError:
            selected, _ = train_test_split(
                remainder.index,
                train_size=remaining_needed,
                random_state=int(seed) + role_seed_offset[role],
                stratify=None,
            )
        selected_indices = [*reserved, *(int(value) for value in selected)]
        capped_frames.append(frame.loc[sorted(selected_indices)].copy())
    return pd.concat(capped_frames, axis=0, ignore_index=True)


def _sample_explanation_manifest(
    manifest: pd.DataFrame,
    *,
    n_per_class: int,
    label_col: str,
    seed: int,
) -> pd.DataFrame:
    """Sample uncapped temporal roles for class-balanced attribution extraction."""
    if n_per_class <= 0:
        return manifest.iloc[:0].copy()
    rng = np.random.default_rng(int(seed) + 97_531)
    sampled: list[pd.DataFrame] = []
    for role in ("train", "val", "test"):
        role_frame = manifest[manifest["role"] == role]
        for _, class_frame in role_frame.groupby(label_col, sort=True, dropna=False):
            take = min(int(n_per_class), len(class_frame))
            if take <= 0:
                continue
            selected = rng.choice(class_frame.index.to_numpy(), size=take, replace=False)
            sampled.append(class_frame.loc[selected].copy())
    if not sampled:
        return manifest.iloc[:0].copy()
    return pd.concat(sampled, axis=0, ignore_index=True)


def _validate_shap_budget_sidecars(
    sidecars: dict[tuple[str, int], Path],
    *,
    analysis: dict[str, Any],
) -> None:
    if not bool(analysis.get("enabled", False)):
        return
    budgets = [int(value) for value in analysis.get("budgets", [])]
    if not budgets:
        raise ValueError("Enabled SHAP budget analysis has no budgets")
    required_rows = max(budgets)
    for case in analysis.get("cases", []):
        key = (str(case["config_id"]), int(case["seed"]))
        sidecar = sidecars.get(key)
        if sidecar is None or not sidecar.exists():
            raise ValueError(f"SHAP budget case has no explanation manifest: {key}")
        frame = read_table(sidecar)
        role = str(case.get("role", "test"))
        role_frame = frame[frame["role"].astype(str) == role]
        if len(role_frame) < required_rows:
            raise ValueError(
                f"SHAP budget case {key} role={role} has {len(role_frame)} rows; "
                f"at least {required_rows} are required"
            )


_MONTH_RE = re.compile(r"^M-(\d{4})-(\d{1,2})$")
_WEEK_RE = re.compile(r"^W-(\d{4})-(\d{1,2})$")
_DAY_RE = re.compile(r"^(\d{8})$")


def _period_to_ordinal(period: Any) -> int | None:
    p = str(period)
    m = _MONTH_RE.match(p)
    if m:
        year = int(m.group(1))
        month = int(m.group(2))
        try:
            return dt.date(year, month, 1).toordinal()
        except ValueError:
            return None

    w = _WEEK_RE.match(p)
    if w:
        year = int(w.group(1))
        week = int(w.group(2))
        try:
            return dt.date.fromisocalendar(year, week, 1).toordinal()
        except ValueError:
            return None

    d = _DAY_RE.match(p)
    if d:
        raw = d.group(1)
        try:
            return dt.date(int(raw[0:4]), int(raw[4:6]), int(raw[6:8])).toordinal()
        except ValueError:
            return None

    return None


def _period_bounds(series: pd.Series) -> tuple[int, int]:
    vals = series.dropna().astype(str).unique()
    if len(vals) == 0:
        raise ValueError("Temporal ordering validation failed: empty period set")
    ordinals = [_period_to_ordinal(v) for v in vals]
    if any(v is None for v in ordinals):
        bad = [str(v) for v, o in zip(vals, ordinals) if o is None]
        raise ValueError(f"Temporal ordering validation failed: unparseable period labels {bad[:5]}")
    parsed = [int(v) for v in ordinals if v is not None]
    return min(parsed), max(parsed)


def _validate_manifest(
    manifest: pd.DataFrame,
    *,
    id_col: str,
    time_col: str,
    is_in_time: bool,
) -> None:
    roles = {r: manifest[manifest["role"] == r][id_col] for r in ["train", "val", "test"]}
    if len(set(roles["train"]).intersection(set(roles["val"]))) > 0:
        raise ValueError("Leakage detected: train/val overlap")
    if len(set(roles["train"]).intersection(set(roles["test"]))) > 0:
        raise ValueError("Leakage detected: train/test overlap")
    if len(set(roles["val"]).intersection(set(roles["test"]))) > 0:
        raise ValueError("Leakage detected: val/test overlap")

    if is_in_time:
        return

    t_train = pd.to_datetime(manifest[manifest["role"] == "train"][time_col])
    t_val = pd.to_datetime(manifest[manifest["role"] == "val"][time_col])
    t_test = pd.to_datetime(manifest[manifest["role"] == "test"][time_col])

    if t_train.empty or t_val.empty or t_test.empty:
        raise ValueError("Temporal split has empty role set")

    # Primary check when timestamps are usable.
    if t_train.notna().any() and t_val.notna().any() and t_test.notna().any():
        if t_train.max() >= t_val.min():
            raise ValueError("Temporal ordering violation: train must be strictly before val")
        if t_val.max() >= t_test.min():
            raise ValueError("Temporal ordering violation: val must be strictly before test")
        return

    # Fallback when timestamp values are missing/NaT: validate by period label order.
    if "period" not in manifest.columns:
        raise ValueError("Temporal ordering validation failed: missing period column with unusable timestamps")
    train_min, train_max = _period_bounds(manifest[manifest["role"] == "train"]["period"])
    val_min, val_max = _period_bounds(manifest[manifest["role"] == "val"]["period"])
    test_min, test_max = _period_bounds(manifest[manifest["role"] == "test"]["period"])
    if train_max >= val_min:
        raise ValueError("Temporal ordering violation (period fallback): train must be strictly before val")
    if val_max >= test_min:
        raise ValueError("Temporal ordering violation (period fallback): val must be strictly before test")


def _summary_row(manifest: pd.DataFrame, spec: SplitSpec, variant: str) -> dict[str, Any]:
    by_role = manifest.groupby("role").size().to_dict()
    train_classes = set(manifest.loc[manifest["role"] == "train", "label"].tolist())
    test_classes = set(manifest.loc[manifest["role"] == "test", "label"].tolist())
    novel_classes = sorted(test_classes - train_classes)
    n_test = int(by_role.get("test", 0))
    n_novel = int(
        manifest[(manifest["role"] == "test") & (~manifest["label"].isin(train_classes))].shape[0]
    )
    class_coverage = float(1.0 - (n_novel / max(n_test, 1)))
    return {
        "dataset": manifest["dataset_id"].iloc[0],
        "protocol": spec.protocol_id,
        "config_id": spec.config_id,
        "variant": variant,
        "seed": int(manifest["seed"].iloc[0]),
        "n_train": int(by_role.get("train", 0)),
        "n_val": int(by_role.get("val", 0)),
        "n_test": int(by_role.get("test", 0)),
        "n_classes": int(manifest["label"].nunique()),
        "novel_class_samples": n_novel,
        "novel_class_labels": ",".join(str(x) for x in novel_classes),
        "class_coverage_train_test": class_coverage,
    }


def _collect_exclusion_rows(
    manifest: pd.DataFrame,
    *,
    min_samples_per_class: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dataset_id = str(manifest["dataset_id"].iloc[0])
    protocol_id = str(manifest["protocol_id"].iloc[0])
    config_id = str(manifest["config_id"].iloc[0])
    seed = int(manifest["seed"].iloc[0])

    if min_samples_per_class > 0:
        counts = (
            manifest.groupby(["role", "label"], dropna=False)
            .size()
            .rename("n_samples")
            .reset_index()
        )
        low_counts = counts[counts["n_samples"] < min_samples_per_class]
        for _, r in low_counts.iterrows():
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "protocol_id": protocol_id,
                    "config_id": config_id,
                    "seed": seed,
                    "role": str(r["role"]),
                    "class_id": r["label"],
                    "n_samples": int(r["n_samples"]),
                    "threshold": int(min_samples_per_class),
                    "reason": "below_min_samples_per_class",
                }
            )

    train_classes = set(manifest.loc[manifest["role"] == "train", "label"].tolist())
    test_counts = (
        manifest[manifest["role"] == "test"]
        .groupby("label", dropna=False)
        .size()
        .rename("n_samples")
        .reset_index()
    )
    novel_rows = test_counts[~test_counts["label"].isin(train_classes)]
    for _, r in novel_rows.iterrows():
        rows.append(
            {
                "dataset_id": dataset_id,
                "protocol_id": protocol_id,
                "config_id": config_id,
                "seed": seed,
                "role": "test",
                "class_id": r["label"],
                "n_samples": int(r["n_samples"]),
                "threshold": int(min_samples_per_class),
                "reason": "novel_class_in_test",
            }
        )
    return rows


def _resolve_output_path(out_root: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return (out_root / p).resolve()


def _empty_exclusion_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "dataset_id",
            "protocol_id",
            "config_id",
            "seed",
            "role",
            "class_id",
            "n_samples",
            "threshold",
            "reason",
            "boundary_timestamp",
            "boundary_start_timestamp",
            "boundary_end_timestamp",
            "boundary_overlap_seconds",
        ]
    )


def _build_and_write_class_temporal_map(*, out_root: Path, spec: Any, index_df: pd.DataFrame, path: Path) -> None:
    class_map = compute_class_temporal_map(
        index_df,
        label_col=spec.label_col,
        period_col=spec.period_col,
    ).rename(
        columns={
            spec.label_col: "class_id",
            spec.period_col: "period",
        }
    )
    class_map.insert(0, "dataset_id", spec.dataset_id)
    write_table(class_map, path)


def _sort_exclusion_df(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [c for c in ["dataset_id", "protocol_id", "config_id", "seed", "role", "class_id"] if c in df.columns]
    if sort_cols:
        return df.sort_values(sort_cols).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate temporal split manifests")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    dataset_cfg_path = exp_cfg["dataset_config"]
    protocol_path = exp_cfg["temporal_protocol_path"]
    protocols = exp_cfg["protocol_ids"]
    dataset_key = exp_cfg["dataset_key"]
    variant = str(exp_cfg.get("variant", "FULL"))
    seed_list = [int(s) for s in exp_cfg.get("seed_list", [42])]
    allowed_config_ids_raw = exp_cfg.get("allowed_config_ids")
    allowed_config_ids = set(allowed_config_ids_raw) if allowed_config_ids_raw else None
    role_caps_raw = exp_cfg.get("manifest_role_caps", {}) or {}
    role_caps = {str(role): int(cap) for role, cap in role_caps_raw.items()}
    manifest_min_per_class = int(exp_cfg.get("manifest_min_per_class", 0))
    explanation_n_per_class = int(exp_cfg.get("explanation_manifest_n_per_class", 0))
    if explanation_n_per_class < 0:
        raise ValueError("explanation_manifest_n_per_class must be non-negative")
    temporal_boundary_policy = str(exp_cfg.get("temporal_boundary_policy", "error"))
    if temporal_boundary_policy not in {"error", "purge_ties", "purge_overlaps"}:
        raise ValueError(
            "temporal_boundary_policy must be one of: error, purge_ties, purge_overlaps"
        )
    temporal_boundary_max_overlap_seconds = float(
        exp_cfg.get("temporal_boundary_max_overlap_seconds", 0.0)
    )
    if temporal_boundary_max_overlap_seconds < 0:
        raise ValueError("temporal_boundary_max_overlap_seconds must be non-negative")
    if (
        temporal_boundary_policy != "purge_overlaps"
        and temporal_boundary_max_overlap_seconds != 0.0
    ):
        raise ValueError(
            "temporal_boundary_max_overlap_seconds is only valid with "
            "temporal_boundary_policy: purge_overlaps"
        )

    spec = load_dataset_spec(dataset_cfg_path)
    index_df = read_table(spec.index_path)
    required_index = {spec.id_col, spec.label_col, spec.period_col, spec.time_col}
    missing_index = required_index - set(index_df.columns)
    if missing_index:
        raise ValueError(f"Missing columns in index table: {sorted(missing_index)}")

    protocol_cfg = read_yaml(protocol_path)
    global_cfg = protocol_cfg.get("global", {}) if isinstance(protocol_cfg, dict) else {}
    min_samples_per_class = int(global_cfg.get("min_samples_per_class", 0))
    exclusion_rel = str(global_cfg.get("rare_class_policy", {}).get("log_to", "results/data_exclusion_log.csv"))
    class_map_rel = str(global_cfg.get("disappearing_class_policy", {}).get("log_to", "results/class_temporal_map.csv"))

    out_root = Path(exp_cfg.get("output_root", ".")).resolve()
    split_dir = out_root / "splits" / spec.dataset_id
    summary_path = out_root / "results" / "tables" / "split_summary.csv"
    exclusion_log_path = _resolve_output_path(out_root, exclusion_rel)
    class_map_path = _resolve_output_path(out_root, class_map_rel)
    ensure_dirs(split_dir, summary_path.parent, exclusion_log_path.parent, class_map_path.parent)

    summary_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    explanation_paths: dict[tuple[str, int], Path] = {}
    _build_and_write_class_temporal_map(out_root=out_root, spec=spec, index_df=index_df, path=class_map_path)

    for protocol_id in protocols:
        split_specs = _build_split_specs(
            protocol_cfg,
            protocol_id,
            dataset_key,
            variant,
            allowed_config_ids=allowed_config_ids,
        )
        for split_spec in split_specs:
            for seed in seed_list:
                manifest = _build_manifest(
                    index_df,
                    spec=split_spec,
                    seed=seed,
                    id_col=spec.id_col,
                    label_col=spec.label_col,
                    period_col=spec.period_col,
                    time_col=spec.time_col,
                    dataset_id=spec.dataset_id,
                )

                # Use the same manifest column names for all three datasets.
                full_manifest = manifest.rename(columns={spec.id_col: "sample_id", spec.label_col: "label", spec.time_col: "timestamp", spec.period_col: "period"})
                embargo_rows: list[dict[str, Any]] = []
                embargo_by_role = {"train": 0, "val": 0, "test": 0}
                if temporal_boundary_policy in {"purge_ties", "purge_overlaps"}:
                    max_overlap_seconds = (
                        temporal_boundary_max_overlap_seconds
                        if temporal_boundary_policy == "purge_overlaps"
                        else 0.0
                    )
                    full_manifest, embargo_rows, embargo_by_role = (
                        _purge_temporal_boundary_overlaps(
                            full_manifest,
                            time_col="timestamp",
                            is_in_time=split_spec.is_in_time,
                            max_overlap_seconds=max_overlap_seconds,
                        )
                    )
                explanation_manifest = _sample_explanation_manifest(
                    full_manifest,
                    n_per_class=explanation_n_per_class,
                    label_col="label",
                    seed=seed,
                )
                manifest = _cap_manifest_roles(
                    full_manifest,
                    role_caps=role_caps,
                    label_col="label",
                    seed=seed,
                    min_per_class=manifest_min_per_class,
                )

                if manifest.empty or not _has_all_roles(manifest):
                    print(
                        f"Skipping split {split_spec.config_id} seed={seed}: empty role partition "
                        f"(likely unavailable periods in the current dataset index)."
                    )
                    continue

                _validate_manifest(
                    manifest,
                    id_col="sample_id",
                    time_col="timestamp",
                    is_in_time=split_spec.is_in_time,
                )

                out_path = split_dir / split_spec.protocol_id / f"{split_spec.config_id}__seed{seed}.csv"
                write_table(manifest, out_path)
                explanation_path: Path | None = None
                if explanation_n_per_class > 0:
                    if explanation_manifest.empty or not _has_all_roles(explanation_manifest):
                        raise ValueError(
                            f"Explanation manifest has an empty role: {split_spec.config_id} seed={seed}"
                        )
                    _validate_manifest(
                        explanation_manifest,
                        id_col="sample_id",
                        time_col="timestamp",
                        is_in_time=split_spec.is_in_time,
                    )
                    explanation_path = out_path.with_suffix(".explain.parquet")
                    write_table(explanation_manifest, explanation_path)
                    explanation_paths[(split_spec.config_id, int(seed))] = explanation_path
                summary_row = _summary_row(manifest, split_spec, variant)
                explanation_by_role = explanation_manifest.groupby("role").size().to_dict()
                summary_row.update(
                    {
                        "manifest_sampling": "stratified_role_cap" if role_caps else "uncapped",
                        "manifest_train_cap": int(role_caps.get("train", 0)),
                        "manifest_val_cap": int(role_caps.get("val", 0)),
                        "manifest_test_cap": int(role_caps.get("test", 0)),
                        "manifest_min_per_class": manifest_min_per_class,
                        "temporal_boundary_policy": temporal_boundary_policy,
                        "temporal_boundary_max_overlap_seconds": (
                            temporal_boundary_max_overlap_seconds
                        ),
                        "n_embargo_train": int(embargo_by_role["train"]),
                        "n_embargo_val": int(embargo_by_role["val"]),
                        "n_embargo_test": int(embargo_by_role["test"]),
                        "explanation_manifest": (
                            str(explanation_path) if explanation_path is not None else ""
                        ),
                        "explanation_n_per_class_cap": explanation_n_per_class,
                        "n_explanation_train": int(explanation_by_role.get("train", 0)),
                        "n_explanation_val": int(explanation_by_role.get("val", 0)),
                        "n_explanation_test": int(explanation_by_role.get("test", 0)),
                    }
                )
                summary_rows.append(summary_row)
                exclusion_rows.extend(embargo_rows)
                exclusion_rows.extend(
                    _collect_exclusion_rows(
                        full_manifest,
                        min_samples_per_class=min_samples_per_class,
                    )
                )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        write_table(summary_df.sort_values(["dataset", "protocol", "config_id", "seed"]), summary_path)
    else:
        write_table(summary_df, summary_path)
    exclusion_df = _empty_exclusion_df() if not exclusion_rows else pd.DataFrame(exclusion_rows)
    write_table(_sort_exclusion_df(exclusion_df), exclusion_log_path)
    _validate_shap_budget_sidecars(
        explanation_paths,
        analysis=exp_cfg.get("shap_budget_analysis", {}) or {},
    )
    print(f"Generated {len(summary_rows)} split manifests")


if __name__ == "__main__":
    main()
