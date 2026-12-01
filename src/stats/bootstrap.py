from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def percentile_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo = float(np.quantile(values, alpha / 2.0))
    hi = float(np.quantile(values, 1.0 - alpha / 2.0))
    return lo, hi


def hierarchical_bootstrap_mean(
    df: pd.DataFrame,
    *,
    group_col: str,
    value_col: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    groups = list(df[group_col].dropna().unique())
    if not groups:
        raise ValueError("No groups found for hierarchical bootstrap")

    samples = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(groups, size=len(groups), replace=True)
        group_means = []
        for g in sampled_groups:
            subset = df[df[group_col] == g][value_col].to_numpy(dtype=float)
            if subset.size == 0:
                continue
            resampled = rng.choice(subset, size=subset.size, replace=True)
            group_means.append(float(np.mean(resampled)))
        if group_means:
            samples.append(float(np.mean(group_means)))

    if not samples:
        raise ValueError("Bootstrap produced no samples")

    arr = np.asarray(samples, dtype=float)
    ci_low, ci_high = percentile_ci(arr)
    return {
        "mean": float(np.mean(arr)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_bootstrap": float(len(arr)),
    }


def summarize_by_group(
    df: pd.DataFrame,
    *,
    group_cols: Iterable[str],
    value_col: str,
) -> pd.DataFrame:
    return (
        df.groupby(list(group_cols), dropna=False)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
