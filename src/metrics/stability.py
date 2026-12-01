from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, spearmanr, wasserstein_distance


@dataclass
class StabilityComponents:
    tko_at_10: float
    spearman_rho: float
    kendall_tau: float
    sign_stability: float
    w1_shift: float
    edi: float


def tko_at_k(rank_t1: list[str], rank_t2: list[str], k: int = 10) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    k_eff = min(k, len(rank_t1), len(rank_t2))
    if k_eff == 0:
        return float("nan")
    top_t1 = set(rank_t1[:k_eff])
    top_t2 = set(rank_t2[:k_eff])
    return len(top_t1.intersection(top_t2)) / float(k_eff)


def rank_correlation(values_t1: np.ndarray, values_t2: np.ndarray) -> tuple[float, float]:
    rho, _ = spearmanr(values_t1, values_t2)
    tau, _ = kendalltau(values_t1, values_t2)
    return float(rho), float(tau)


def sign_stability(values_t1: np.ndarray, values_t2: np.ndarray, eps: float = 1e-6) -> float:
    a = np.asarray(values_t1, dtype=float)
    b = np.asarray(values_t2, dtype=float)
    mask = np.maximum(np.abs(a), np.abs(b)) >= eps
    if mask.sum() == 0:
        return 1.0
    sign_a = np.sign(a[mask])
    sign_b = np.sign(b[mask])
    return float(np.mean(sign_a == sign_b))


def attribution_shift(local_t1: np.ndarray, local_t2: np.ndarray) -> float:
    if local_t1.ndim != 2 or local_t2.ndim != 2:
        raise ValueError("local attribution arrays must be 2D")
    if local_t1.shape[1] != local_t2.shape[1]:
        raise ValueError("attribution arrays must have same feature dimension")

    shifts = []
    for idx in range(local_t1.shape[1]):
        shifts.append(wasserstein_distance(local_t1[:, idx], local_t2[:, idx]))
    return float(np.mean(shifts))


def normalize_spearman(rho: float) -> float:
    return (rho + 1.0) / 2.0


def compute_edi(
    *,
    tko: float,
    rho: float,
    sign_stab: float,
    w1_shift: float,
    w1_ref95: float,
    weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> float:
    if w1_ref95 <= 0:
        raise ValueError("w1_ref95 must be positive")

    shift_norm = min(w1_shift / w1_ref95, 1.0)
    rho_norm = normalize_spearman(rho)
    # Weight order follows the EDI equation and configuration contract:
    # TKO, Spearman, sign stability, then normalized Wasserstein-1.
    w_tko, w_rho, w_sign, w_w1 = weights
    return float(
        w_tko * (1 - tko)
        + w_rho * (1 - rho_norm)
        + w_sign * (1 - sign_stab)
        + w_w1 * shift_norm
    )


def compute_stability_components(
    *,
    feature_names: list[str],
    global_t1: np.ndarray,
    global_t2: np.ndarray,
    local_t1: np.ndarray,
    local_t2: np.ndarray,
    w1_ref95: float,
    k: int = 10,
) -> StabilityComponents:
    idx_t1 = np.argsort(-np.abs(global_t1))
    idx_t2 = np.argsort(-np.abs(global_t2))
    rank_t1 = [feature_names[i] for i in idx_t1]
    rank_t2 = [feature_names[i] for i in idx_t2]

    tko = tko_at_k(rank_t1, rank_t2, k=k)
    rho, tau = rank_correlation(np.abs(global_t1), np.abs(global_t2))
    sstab = sign_stability(global_t1, global_t2)
    w1 = attribution_shift(local_t1, local_t2)
    edi = compute_edi(tko=tko, rho=rho, sign_stab=sstab, w1_shift=w1, w1_ref95=w1_ref95)

    return StabilityComponents(
        tko_at_10=tko,
        spearman_rho=rho,
        kendall_tau=tau,
        sign_stability=sstab,
        w1_shift=w1,
        edi=edi,
    )
