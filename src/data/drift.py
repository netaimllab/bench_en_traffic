from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


def compute_psi(reference: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    tgt = np.asarray(target, dtype=float)

    ref = ref[np.isfinite(ref)]
    tgt = tgt[np.isfinite(tgt)]
    if ref.size == 0 or tgt.size == 0:
        return math.nan

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if edges.size < 3:
        # Quantile edges collapse for binary and other low-cardinality fields.
        # Midpoint bins preserve their probability shifts instead of returning 0.
        unique_ref = np.unique(ref)
        if unique_ref.size == 1:
            center = float(unique_ref[0])
            tolerance = max(abs(center) * 1e-9, 1e-9)
            edges = np.asarray(
                [-np.inf, center - tolerance, center + tolerance, np.inf],
                dtype=float,
            )
        else:
            midpoints = (unique_ref[:-1] + unique_ref[1:]) / 2.0
            edges = np.concatenate(([-np.inf], midpoints, [np.inf])).astype(float)
    else:
        # Include target values outside the reference range. np.histogram would
        # otherwise silently discard them and understate severe distribution shift.
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    tgt_hist, _ = np.histogram(tgt, bins=edges)

    ref_prop = ref_hist / max(ref_hist.sum(), 1)
    tgt_prop = tgt_hist / max(tgt_hist.sum(), 1)

    eps = 1e-8
    ref_prop = np.clip(ref_prop, eps, 1.0)
    tgt_prop = np.clip(tgt_prop, eps, 1.0)

    return float(np.sum((tgt_prop - ref_prop) * np.log(tgt_prop / ref_prop)))


def feature_category(feature_name: str) -> str:
    """Map CESNET tabular features to operationally meaningful categories."""
    name = str(feature_name).upper()
    if name.startswith("PSIZE_") or name in {
        "BYTES",
        "BYTES_REV",
        "PACKETS",
        "PACKETS_REV",
        "PPI_LEN",
    }:
        return "packet_size_volume"
    if name.startswith("IPT_") or name in {
        "DURATION",
        "PPI_DURATION",
        "PPI_ROUNDTRIPS",
    }:
        return "timing_interarrival"
    if name.startswith("FLAG_") or name.startswith("FLOW_ENDREASON_"):
        return "transport_state"
    if name in {"DST_ASN", "DST_PORT", "SRC_PORT", "PROTOCOL", "ID"}:
        return "network_identifier"
    if name.startswith("QUIC_"):
        return "quic_metadata"
    return "other"


def compute_mmd_rbf(
    x: np.ndarray,
    y: np.ndarray,
    *,
    gamma: float | None = None,
    max_samples: int = 1000,
    seed: int = 42,
    block_size: int = 256,
) -> float:
    """Maximum Mean Discrepancy with RBF kernel (median heuristic for bandwidth).

    The within-sample kernel means exclude the diagonal. Return the square
    root of the resulting squared discrepancy after clipping it at zero.
    Large samples are subsampled before kernel evaluation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # Filter rows with any NaN/inf
    x = x[np.all(np.isfinite(x), axis=1)]
    y = y[np.all(np.isfinite(y), axis=1)]
    if x.shape[0] < 2 or y.shape[0] < 2:
        return float("nan")

    # Subsample for efficiency
    rng = np.random.default_rng(seed)
    if x.shape[0] > max_samples:
        x = x[rng.choice(x.shape[0], max_samples, replace=False)]
    if y.shape[0] > max_samples:
        y = y[rng.choice(y.shape[0], max_samples, replace=False)]

    # Median heuristic for bandwidth
    if gamma is None:
        xy = np.vstack([x, y])
        # Pairwise squared distances on a subsample for the median
        sub_n = min(1000, xy.shape[0])
        sub = xy[rng.choice(xy.shape[0], sub_n, replace=False)]
        norms = np.sum(sub * sub, axis=1)
        dists_sq = np.maximum(
            norms[:, None] + norms[None, :] - 2.0 * (sub @ sub.T),
            0.0,
        )
        positive_distances = dists_sq[dists_sq > 0]
        median_dist_sq = (
            float(np.median(positive_distances))
            if positive_distances.size
            else 1.0
        )
        gamma = 1.0 / max(median_dist_sq, 1e-10)

    def _rbf_mean(a: np.ndarray, b: np.ndarray, *, remove_diagonal: bool) -> float:
        total = 0.0
        count = 0
        b_norms = np.sum(b * b, axis=1)[None, :]
        for start in range(0, len(a), int(block_size)):
            stop = min(start + int(block_size), len(a))
            a_block = a[start:stop]
            a_norms = np.sum(a_block * a_block, axis=1)[:, None]
            distances = np.maximum(
                a_norms + b_norms - 2.0 * (a_block @ b.T),
                0.0,
            )
            kernel = np.exp(-float(gamma) * distances)
            block_sum = float(kernel.sum())
            block_count = int(kernel.size)
            if remove_diagonal:
                local_rows = np.arange(stop - start)
                global_rows = np.arange(start, stop)
                block_sum -= float(kernel[local_rows, global_rows].sum())
                block_count -= stop - start
            total += block_sum
            count += block_count
        return total / max(count, 1)

    kxx = _rbf_mean(x, x, remove_diagonal=True)
    kyy = _rbf_mean(y, y, remove_diagonal=True)
    kxy = _rbf_mean(x, y, remove_diagonal=False)
    mmd2 = kxx + kyy - 2.0 * kxy
    return float(max(mmd2, 0.0)) ** 0.5  # Return MMD (not MMD^2)


def compute_feature_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: Iterable[str],
    *,
    compute_multivariate_mmd: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Compute per-feature drift metrics and optional multivariate MMD.

    Returns:
        (per_feature_df, mmd_value): Per-feature DataFrame and scalar MMD.
        If compute_multivariate_mmd is False, mmd_value is NaN.
    """
    feat_list = list(feature_names)
    rows: list[dict[str, float | str]] = []
    for feat in feat_list:
        x_raw = train_df[feat].to_numpy(dtype=float, copy=False)
        y_raw = test_df[feat].to_numpy(dtype=float, copy=False)
        x = x_raw[np.isfinite(x_raw)]
        y = y_raw[np.isfinite(y_raw)]

        psi = compute_psi(x, y)
        if x.size == 0 or y.size == 0:
            ks_stat, ks_p, w1 = float("nan"), float("nan"), float("nan")
        else:
            # CESNET histogram/count features contain many ties; the asymptotic
            # method is deterministic and avoids repeated failed exact attempts.
            ks_stat, ks_p = ks_2samp(x, y, method="asymp")
            w1 = wasserstein_distance(x, y)

        rows.append(
            {
                "feature": feat,
                "psi": float(psi),
                "ks_stat": float(ks_stat),
                "ks_p": float(ks_p),
                "wasserstein": float(w1),
            }
        )

    mmd_val = float("nan")
    if compute_multivariate_mmd and feat_list:
        x_multi = train_df[feat_list].to_numpy(dtype=float)
        y_multi = test_df[feat_list].to_numpy(dtype=float)
        mmd_val = compute_mmd_rbf(x_multi, y_multi)

    return pd.DataFrame(rows), mmd_val
