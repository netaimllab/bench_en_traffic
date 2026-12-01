from __future__ import annotations

import numpy as np
import pandas as pd

from src.cli.analyze_monitor_budget import (
    BudgetArtifact,
    _nested_positions,
    _pair_budget_row,
    _parse_role,
    _wilson_interval,
)
from src.metrics.stability import (
    attribution_shift,
    compute_edi,
    rank_correlation,
    sign_stability,
    tko_at_k,
)


def test_nested_positions_are_deterministic_nested_and_full_ordered() -> None:
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{index}" for index in range(10)],
            "label": [0] * 8 + [1] * 2,
            "y_pred": [0] * 8 + [1] * 2,
        }
    )
    first = _nested_positions(
        meta,
        class_id=0,
        budgets=[2, 4, 8],
        artifact_key="run-a",
        seed=2026,
    )
    second = _nested_positions(
        meta,
        class_id=0,
        budgets=[2, 4, 8],
        artifact_key="run-a",
        seed=2026,
    )
    assert np.array_equal(first[2], second[2])
    assert set(first[2]).issubset(set(first[4]))
    assert np.array_equal(first[8], np.arange(8))


def test_nested_positions_caps_at_available_support() -> None:
    meta = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "label": [3, 3],
            "y_pred": [3, 3],
        }
    )
    positions = _nested_positions(
        meta,
        class_id=3,
        budgets=[1, 10],
        artifact_key="run-b",
        seed=42,
    )
    assert len(positions[1]) == 1
    assert np.array_equal(positions[10], np.array([0, 1]))


def test_nested_positions_excludes_misclassified_samples() -> None:
    meta = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "label": [3, 3, 3, 4],
            "y_pred": [3, 1, 3, 4],
        }
    )
    positions = _nested_positions(
        meta,
        class_id=3,
        budgets=[10],
        artifact_key="run-c",
        seed=42,
    )
    assert np.array_equal(positions[10], np.array([0, 2]))


def test_parse_role_maps_s2_role_suffixes() -> None:
    assert _parse_role("run-a::train") == ("run-a", "_train")
    assert _parse_role("run-a::test") == ("run-a", "")
    assert _parse_role("run-a") == ("run-a", "")


def test_pair_full_budget_reproduces_production_components() -> None:
    features = [f"f{index}" for index in range(12)]
    local_a = np.vstack(
        [np.arange(1, 13), np.arange(2, 14), np.arange(20, 32)]
    ).astype(float)
    local_b = np.vstack(
        [np.arange(2, 14), np.arange(4, 16), np.arange(30, 42)]
    ).astype(float)
    meta = pd.DataFrame(
        {
            "sample_id": ["a", "b", "misclassified"],
            "label": [0, 0, 0],
            "y_pred": [0, 0, 1],
        }
    )
    artifact_a = BudgetArtifact("run-a", local_a, meta, features)
    artifact_b = BudgetArtifact("run-b", local_b, meta, features)
    correct_a = local_a[:2]
    correct_b = local_b[:2]
    abs_a = np.mean(np.abs(correct_a), axis=0)
    abs_b = np.mean(np.abs(correct_b), axis=0)
    signed_a = np.mean(correct_a, axis=0)
    signed_b = np.mean(correct_b, axis=0)
    rank_a = [features[index] for index in np.argsort(-abs_a)]
    rank_b = [features[index] for index in np.argsort(-abs_b)]
    rho, _ = rank_correlation(abs_a, abs_b)
    w1 = attribution_shift(correct_a, correct_b)
    expected = compute_edi(
        tko=tko_at_k(rank_a, rank_b, k=10),
        rho=rho,
        sign_stab=sign_stability(signed_a, signed_b, eps=1e-6),
        w1_shift=w1,
        w1_ref95=10.0,
    )
    source_row = pd.Series(
        {
            "dataset_id": "synthetic",
            "protocol_id": "S1_in_time",
            "pair_type": "within_config_cross_seed",
            "model_name": "random_forest",
            "class_id": 0,
            "config_id_t1": "config-a",
            "config_id_t2": "config-a",
            "run_id_t1": "run-a",
            "run_id_t2": "run-b",
            "edi": expected,
        }
    )
    result = _pair_budget_row(
        source_row,
        artifact_a,
        artifact_b,
        budget=100,
        all_budgets=[1, 100],
        seed=2026,
        w1_ref95=10.0,
        sign_eps=1e-6,
    )
    assert result is not None
    assert result["n_class_t1"] == 2
    assert result["n_class_t2"] == 2
    assert np.isclose(result["edi"], expected, atol=1e-12)


def test_wilson_interval_contains_observed_rate() -> None:
    low, high = _wilson_interval(20, 100)
    assert 0.0 < low < 0.2 < high < 1.0
