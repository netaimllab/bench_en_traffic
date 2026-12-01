from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata, wilcoxon


def paired_permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_permutations: int = 10000,
    seed: int = 42,
    exact_max_pairs: int = 16,
) -> float:
    """Two-sided paired sign-permutation test.

    Enumerate every sign assignment for small samples. Larger samples use a
    seeded Monte Carlo approximation with the standard plus-one correction.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Inputs must have the same shape")
    if x.size < 2:
        return float("nan")

    diffs = x - y
    observed = abs(float(np.mean(diffs)))

    if diffs.size <= exact_max_pairs:
        extreme = 0
        total = 2 ** diffs.size
        tolerance = np.finfo(float).eps * max(1.0, observed) * 8.0
        for signs in itertools.product((-1.0, 1.0), repeat=diffs.size):
            permuted = abs(float(np.mean(diffs * np.asarray(signs))))
            extreme += int(permuted >= observed - tolerance)
        return float(extreme / total)

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, diffs.size), replace=True)
    permuted = np.abs((signs * diffs).mean(axis=1))
    pval = (np.sum(permuted >= observed) + 1) / (n_permutations + 1)
    return float(pval)


def paired_rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Paired rank-biserial correlation for ``a - b``.

    Positive values indicate that ``a`` tends to exceed ``b``. Zero
    differences are omitted, matching the Wilcoxon signed-rank convention.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Inputs must have the same shape")
    differences = x - y
    differences = differences[differences != 0]
    if differences.size == 0:
        return 0.0
    ranks = rankdata(np.abs(differences), method="average")
    positive = float(ranks[differences > 0].sum())
    negative = float(ranks[differences < 0].sum())
    return float((positive - negative) / (positive + negative))


def wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Inputs must have the same shape")
    if x.size < 2:
        return float("nan")

    try:
        _, p = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided", mode="auto")
    except ValueError:
        return float("nan")
    return float(p)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m

    running_max = 0.0
    for i, (idx, p) in enumerate(indexed):
        adj = (m - i) * p
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)

    return adjusted


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")

    gt = 0
    lt = 0
    for xi in x:
        gt += int(np.sum(xi > y))
        lt += int(np.sum(xi < y))

    n = x.size * y.size
    return float((gt - lt) / n)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m

    prev = 1.0
    for rank, (idx, p) in enumerate(reversed(indexed), start=1):
        q = p * m / (m - rank + 1)
        prev = min(prev, q)
        adjusted[idx] = min(prev, 1.0)
    return adjusted
