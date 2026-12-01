from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError


SUPPORTED_EXT = {".csv", ".parquet"}


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported extension {suffix!r}; expected one of {sorted(SUPPORTED_EXT)}")
    if suffix == ".csv":
        try:
            return pd.read_csv(p)
        except EmptyDataError:
            return pd.DataFrame()
    return pd.read_parquet(p)


BLOCKED_META_COLS = frozenset({
    "period", "timestamp", "role", "seed", "config_id", "protocol_id", "dataset_id",
})


def get_feature_columns(
    df: pd.DataFrame,
    *,
    id_col: str = "sample_id",
    label_col: str = "label",
    extra_blocked: frozenset[str] | None = None,
) -> list[str]:
    """Return numeric feature columns, excluding all metadata/ID/label columns.

    This is the single source of truth for feature column selection across the
    entire pipeline (train, explain, drift, metrics).
    """
    blocked = BLOCKED_META_COLS | {id_col, label_col}
    if extra_blocked:
        blocked = blocked | extra_blocked
    return [
        c for c in df.columns
        if c not in blocked and pd.api.types.is_numeric_dtype(df[c])
    ]


def get_configured_feature_columns(
    df: pd.DataFrame,
    dataset_cfg: dict[str, Any],
) -> list[str]:
    """Resolve an explicit dataset feature policy and validate the raw schema.

    CESNET exports contain numeric auxiliary fields alongside model features.
    Automatic numeric-column selection is therefore unsafe. Real dataset configs
    use an ordered ``feature_policy.include`` allowlist and account for every
    remaining numeric export column in ``feature_policy.exclude``. Synthetic and
    legacy test configs without a policy retain the generic selector.
    """
    id_col = str(dataset_cfg.get("id_col", "sample_id"))
    label_col = str(dataset_cfg.get("label_col", "label"))
    policy = dataset_cfg.get("feature_policy")
    if policy is None:
        return get_feature_columns(df, id_col=id_col, label_col=label_col)
    if not isinstance(policy, dict):
        raise ValueError("dataset feature_policy must be a mapping")

    include = policy.get("include", [])
    exclude = policy.get("exclude", [])
    if not isinstance(include, list) or not all(isinstance(c, str) for c in include):
        raise ValueError("feature_policy.include must be a list of column names")
    if not isinstance(exclude, list) or not all(isinstance(c, str) for c in exclude):
        raise ValueError("feature_policy.exclude must be a list of column names")
    if not include:
        raise ValueError("feature_policy.include must not be empty")
    if len(include) != len(set(include)):
        raise ValueError("feature_policy.include contains duplicate columns")
    if len(exclude) != len(set(exclude)):
        raise ValueError("feature_policy.exclude contains duplicate columns")

    overlap = sorted(set(include) & set(exclude))
    if overlap:
        raise ValueError(f"feature policy includes and excludes the same columns: {overlap}")
    if "ID" in include or id_col in include or label_col in include:
        raise ValueError("feature policy must not include raw IDs, the sample ID, or the label")

    numeric_candidates = get_feature_columns(df, id_col=id_col, label_col=label_col)
    numeric_set = set(numeric_candidates)
    missing = [c for c in include if c not in df.columns]
    non_numeric = [c for c in include if c in df.columns and c not in numeric_set]
    if missing:
        raise ValueError(f"configured feature columns are missing from the feature table: {missing}")
    if non_numeric:
        raise ValueError(f"configured feature columns must be numeric: {non_numeric}")

    strict_schema = bool(policy.get("strict_numeric_schema", True))
    if strict_schema:
        expected_numeric = set(include) | set(exclude)
        unexpected = sorted(numeric_set - expected_numeric)
        missing_exclusions = sorted(set(exclude) - numeric_set)
        if unexpected:
            raise ValueError(
                "numeric columns are not accounted for by the feature policy: "
                f"{unexpected}"
            )
        if missing_exclusions:
            raise ValueError(
                "configured excluded columns are missing or non-numeric: "
                f"{missing_exclusions}"
            )

    return list(include)


def build_feature_lookup(
    feature_df: pd.DataFrame,
    *,
    id_col: str = "sample_id",
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build an indexed feature lookup table keyed by id_col."""
    if id_col not in feature_df.columns:
        raise ValueError(f"Feature table must include id column '{id_col}'")
    if feature_df[id_col].duplicated().any():
        raise ValueError(f"Feature table has duplicated ids in column '{id_col}'")

    cols = [id_col]
    if feature_cols is None:
        cols.extend([c for c in feature_df.columns if c != id_col])
    else:
        cols.extend([c for c in feature_cols if c != id_col])
    view = feature_df[cols].copy()
    return view.set_index(id_col, drop=False)


def join_manifest_with_features(
    manifest_df: pd.DataFrame,
    feature_lookup: pd.DataFrame,
    *,
    manifest_id_col: str = "sample_id",
    feature_id_col: str = "sample_id",
) -> pd.DataFrame:
    """Join one manifest with features using index-based lookup.

    This avoids repeatedly scanning/merging the full feature table for each run.
    """
    if manifest_id_col not in manifest_df.columns:
        raise ValueError(f"Manifest is missing id column '{manifest_id_col}'")
    if feature_lookup.index.has_duplicates:
        raise ValueError("feature_lookup index contains duplicates")

    ids = manifest_df[manifest_id_col].to_numpy()
    feat = feature_lookup.reindex(ids)
    if feat.shape[1] == 0:
        raise ValueError("feature_lookup has no columns")

    if feature_id_col in feat.columns:
        matched = feat[feature_id_col].notna().to_numpy()
    else:
        first_col = feat.columns[0]
        matched = feat[first_col].notna().to_numpy()

    if not np.all(matched):
        manifest_out = manifest_df.loc[matched].reset_index(drop=True)
        feat = feat.loc[matched]
    else:
        manifest_out = manifest_df.reset_index(drop=True)

    feat = feat.reset_index(drop=True).drop(columns=[feature_id_col], errors="ignore")
    return pd.concat([manifest_out, feat], axis=1)


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df.to_csv(p, index=False)
        return
    if suffix == ".parquet":
        df.to_parquet(p, index=False)
        return
    raise ValueError(f"Unsupported extension {suffix!r}; expected .csv or .parquet")
