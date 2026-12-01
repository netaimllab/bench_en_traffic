from __future__ import annotations

import numpy as np

from src.metrics.stability import (
    compute_edi,
    rank_correlation,
    sign_stability,
    tko_at_k,
)


def test_tko_basic() -> None:
    a = ["f1", "f2", "f3", "f4"]
    b = ["f1", "f3", "f5", "f6"]
    assert tko_at_k(a, b, k=2) == 0.5


def test_rank_corr_identity() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    rho, tau = rank_correlation(x, x)
    assert rho == 1.0
    assert tau == 1.0


def test_sign_stability_eps_masking() -> None:
    a = np.array([0.0, 1.0, -1.0, 1e-8])
    b = np.array([0.0, 2.0, -2.0, -1e-8])
    val = sign_stability(a, b, eps=1e-6)
    assert val == 1.0


def test_compute_edi_range() -> None:
    edi = compute_edi(tko=0.8, rho=0.6, sign_stab=0.9, w1_shift=0.2, w1_ref95=1.0)
    assert 0.0 <= edi <= 1.0


def test_compute_edi_weight_order_matches_equation() -> None:
    common = {
        "tko": 1.0,
        "rho": 1.0,
        "sign_stab": 0.0,
        "w1_shift": 0.0,
        "w1_ref95": 1.0,
    }
    assert compute_edi(**common, weights=(0.0, 0.0, 1.0, 0.0)) == 1.0
    assert compute_edi(**common, weights=(0.0, 0.0, 0.0, 1.0)) == 0.0
