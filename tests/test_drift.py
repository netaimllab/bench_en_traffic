"""Unit tests for src.data.drift module."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.drift import compute_feature_drift, compute_mmd_rbf, compute_psi, feature_category


# ---------------------------------------------------------------------------
# compute_psi
# ---------------------------------------------------------------------------

def test_compute_psi_identical_distributions_returns_near_zero():
    """PSI of a distribution compared with itself should be approximately 0."""
    rng = np.random.default_rng(0)
    x = rng.normal(loc=5.0, scale=2.0, size=500)
    psi = compute_psi(x, x.copy())
    assert psi == pytest.approx(0.0, abs=1e-6)


def test_compute_psi_shifted_distribution_returns_positive():
    """PSI should be positive when the target distribution is shifted."""
    rng = np.random.default_rng(1)
    ref = rng.normal(loc=0.0, scale=1.0, size=1000)
    tgt = rng.normal(loc=3.0, scale=1.0, size=1000)
    psi = compute_psi(ref, tgt)
    assert psi > 0.0


def test_compute_psi_counts_target_values_outside_reference_range():
    reference = np.linspace(0.0, 1.0, 1000)
    target = np.linspace(10.0, 11.0, 1000)
    assert compute_psi(reference, target) > 1.0


def test_compute_psi_detects_binary_probability_shift():
    reference = np.array([0.0] * 900 + [1.0] * 100)
    target = np.array([0.0] * 100 + [1.0] * 900)
    assert compute_psi(reference, target) > 1.0


def test_feature_category_uses_operational_groups():
    assert feature_category("PSIZE_BIN8_REV") == "packet_size_volume"
    assert feature_category("IPT_BIN1") == "timing_interarrival"
    assert feature_category("FLAG_RST") == "transport_state"
    assert feature_category("DST_ASN") == "network_identifier"


def test_compute_psi_empty_reference_returns_nan():
    """PSI with an empty reference array should return NaN."""
    result = compute_psi(np.array([]), np.array([1.0, 2.0, 3.0]))
    assert math.isnan(result)


def test_compute_psi_empty_target_returns_nan():
    """PSI with an empty target array should return NaN."""
    result = compute_psi(np.array([1.0, 2.0, 3.0]), np.array([]))
    assert math.isnan(result)


def test_compute_psi_both_empty_returns_nan():
    """PSI with both arrays empty should return NaN."""
    result = compute_psi(np.array([]), np.array([]))
    assert math.isnan(result)


def test_compute_psi_nan_values_are_filtered():
    """NaN values in input should be silently dropped before computing PSI."""
    rng = np.random.default_rng(2)
    clean = rng.normal(size=200)
    dirty = clean.copy()
    dirty[:10] = np.nan

    psi_clean = compute_psi(clean, clean)
    psi_dirty = compute_psi(dirty, dirty)
    # Both should be near zero (identical underlying data)
    assert psi_clean == pytest.approx(0.0, abs=1e-6)
    assert psi_dirty == pytest.approx(0.0, abs=1e-6)


def test_compute_psi_all_nan_returns_nan():
    """If all values are NaN the result should be NaN."""
    all_nan = np.array([np.nan, np.nan, np.nan])
    result = compute_psi(all_nan, np.array([1.0, 2.0, 3.0]))
    assert math.isnan(result)


# ---------------------------------------------------------------------------
# compute_feature_drift
# ---------------------------------------------------------------------------

def test_compute_feature_drift_returns_expected_columns():
    """Output dataframe should contain feature, psi, ks_stat, ks_p, wasserstein."""
    rng = np.random.default_rng(3)
    n = 200
    train = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.uniform(size=n)})
    test = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.uniform(size=n)})

    result, mmd_val = compute_feature_drift(train, test, feature_names=["f1", "f2"])

    expected_cols = {"feature", "psi", "ks_stat", "ks_p", "wasserstein"}
    assert set(result.columns) == expected_cols
    assert len(result) == 2
    assert list(result["feature"]) == ["f1", "f2"]
    assert np.isfinite(mmd_val)


def test_compute_feature_drift_handles_nan_in_features():
    """Features containing NaN values should not crash the drift computation."""
    rng = np.random.default_rng(4)
    n = 100
    f1 = rng.normal(size=n)
    f1[:20] = np.nan
    train = pd.DataFrame({"f1": f1})
    test = pd.DataFrame({"f1": rng.normal(size=n)})

    result, _ = compute_feature_drift(train, test, feature_names=["f1"])
    assert len(result) == 1
    # PSI should be finite (NaN rows were dropped internally)
    assert np.isfinite(result["psi"].iloc[0])


# ---------------------------------------------------------------------------
# compute_mmd_rbf
# ---------------------------------------------------------------------------

def test_mmd_identical_distributions_near_zero():
    """MMD between samples from the same distribution should be small."""
    rng = np.random.default_rng(10)
    x = rng.normal(0, 1, size=(500, 3))
    y = rng.normal(0, 1, size=(500, 3))
    mmd = compute_mmd_rbf(x, y)
    assert mmd < 0.2  # should be close to 0


def test_mmd_shifted_distributions_positive():
    """MMD between clearly different distributions should be large."""
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, size=(500, 3))
    y = rng.normal(5, 1, size=(500, 3))
    mmd = compute_mmd_rbf(x, y)
    assert mmd > 0.1


def test_mmd_handles_nan():
    """MMD should handle NaN/inf rows gracefully."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=(100, 2))
    x[:10, 0] = np.nan
    y = rng.normal(size=(100, 2))
    mmd = compute_mmd_rbf(x, y)
    assert np.isfinite(mmd)


def test_mmd_too_few_samples_returns_nan():
    """MMD with <2 valid samples should return NaN."""
    x = np.array([[1.0]])
    y = np.array([[2.0], [3.0]])
    mmd = compute_mmd_rbf(x, y)
    assert math.isnan(mmd)


def test_mmd_block_size_does_not_change_result():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(120, 4))
    y = rng.normal(loc=0.2, size=(130, 4))

    small_blocks = compute_mmd_rbf(x, y, block_size=17)
    large_blocks = compute_mmd_rbf(x, y, block_size=256)

    assert small_blocks == pytest.approx(large_blocks, abs=1e-12)
