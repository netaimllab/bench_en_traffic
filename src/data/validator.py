from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    null_ratio: pd.Series
    constant_features: list[str]
    class_counts: pd.DataFrame
    period_counts: pd.DataFrame


def validate_features(
    df: pd.DataFrame,
    *,
    feature_cols: list[str],
    label_col: str,
    period_col: str,
    null_threshold: float = 0.05,
) -> ValidationReport:
    if not feature_cols:
        raise ValueError("feature_cols must not be empty")

    missing = [c for c in [label_col, period_col, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataframe: {missing}")

    null_ratio = df[feature_cols].isnull().mean().sort_values(ascending=False)
    constant_features = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]

    class_counts = (
        df.groupby([period_col, label_col], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values([period_col, "count"], ascending=[True, False])
    )

    period_counts = (
        df.groupby(period_col, dropna=False)
        .size()
        .rename("n_samples")
        .reset_index()
        .sort_values(period_col)
    )

    flagged = null_ratio[null_ratio > null_threshold]
    if not flagged.empty:
        # Report high missing-value rates without rejecting the dataset.
        print(
            "[validator] features above null threshold:",
            {k: float(v) for k, v in flagged.to_dict().items()},
        )

    return ValidationReport(
        null_ratio=null_ratio,
        constant_features=constant_features,
        class_counts=class_counts,
        period_counts=period_counts,
    )


def compute_class_temporal_map(
    df: pd.DataFrame,
    *,
    label_col: str,
    period_col: str,
) -> pd.DataFrame:
    out = (
        df.groupby([label_col, period_col], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    out["present"] = np.where(out["count"] > 0, 1, 0)
    return out.sort_values([label_col, period_col]).reset_index(drop=True)
