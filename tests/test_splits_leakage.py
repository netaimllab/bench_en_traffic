from __future__ import annotations

import pandas as pd
import pytest

from src.cli.make_splits import (
    SplitSpec,
    _build_manifest,
    _cap_manifest_roles,
    _purge_temporal_boundary_overlaps,
    _sample_explanation_manifest,
    _validate_shap_budget_sidecars,
    _validate_manifest,
)


def test_validate_manifest_detects_overlap() -> None:
    m = pd.DataFrame(
        {
            "sample_id": [1, 2, 2],
            "role": ["train", "val", "test"],
            "timestamp": ["2022-01-01", "2022-01-02", "2022-01-03"],
        }
    )

    try:
        _validate_manifest(m, id_col="sample_id", time_col="timestamp", is_in_time=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected leakage validation failure")


def test_validate_manifest_temporal_order() -> None:
    m = pd.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "role": ["train", "val", "test"],
            "timestamp": ["2022-02-01", "2022-01-15", "2022-03-01"],
        }
    )

    try:
        _validate_manifest(m, id_col="sample_id", time_col="timestamp", is_in_time=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected temporal ordering failure")


def test_purge_tied_temporal_boundaries_enforces_strict_order() -> None:
    manifest = pd.DataFrame(
        {
            "dataset_id": ["synthetic"] * 9,
            "protocol_id": ["S2_forward_time"] * 9,
            "config_id": ["S2-test"] * 9,
            "seed": [42] * 9,
            "sample_id": range(1, 10),
            "label": [0, 1, 0, 1, 0, 1, 0, 1, 0],
            "role": ["train"] * 3 + ["val"] * 3 + ["test"] * 3,
            "timestamp": [
                "2024-01-01T00:00:00Z",
                "2024-01-31T23:00:00Z",
                "2024-02-01T00:00:00Z",
                "2024-02-01T00:00:00Z",
                "2024-02-15T00:00:00Z",
                "2024-03-01T00:00:00Z",
                "2024-03-01T00:00:00Z",
                "2024-03-15T00:00:00Z",
                "2024-03-31T00:00:00Z",
            ],
        }
    )

    cleaned, exclusions, removed = _purge_temporal_boundary_overlaps(
        manifest,
        time_col="timestamp",
        is_in_time=False,
        max_overlap_seconds=0,
    )

    assert removed == {"train": 1, "val": 2, "test": 1}
    assert len(exclusions) == 4
    assert {row["reason"] for row in exclusions} == {
        "tied_temporal_boundary_embargo"
    }
    assert {row["boundary_timestamp"] for row in exclusions} == {
        "2024-02-01T00:00:00+00:00",
        "2024-03-01T00:00:00+00:00",
    }
    _validate_manifest(
        cleaned,
        id_col="sample_id",
        time_col="timestamp",
        is_in_time=False,
    )


def test_purge_temporal_boundaries_rejects_excessive_overlap() -> None:
    manifest = pd.DataFrame(
        {
            "dataset_id": ["synthetic"] * 3,
            "protocol_id": ["S2_forward_time"] * 3,
            "config_id": ["S2-test"] * 3,
            "seed": [42] * 3,
            "sample_id": [1, 2, 3],
            "label": [0, 0, 0],
            "role": ["train", "val", "test"],
            "timestamp": [
                "2024-02-02T00:00:00Z",
                "2024-02-01T00:00:00Z",
                "2024-03-01T00:00:00Z",
            ],
        }
    )

    with pytest.raises(ValueError, match="exceeds the declared"):
        _purge_temporal_boundary_overlaps(
            manifest,
            time_col="timestamp",
            is_in_time=False,
            max_overlap_seconds=60,
        )


def test_purge_temporal_boundaries_accepts_bounded_overlap() -> None:
    manifest = pd.DataFrame(
        {
            "dataset_id": ["synthetic"] * 11,
            "protocol_id": ["S2_forward_time"] * 11,
            "config_id": ["S2-test"] * 11,
            "seed": [42] * 11,
            "sample_id": range(1, 12),
            "label": [0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],
            "role": ["train"] * 3 + ["val"] * 4 + ["test"] * 4,
            "timestamp": [
                "2024-01-01T00:00:00Z",
                "2024-02-01T00:00:00Z",
                "2024-02-01T00:02:00Z",
                "2024-02-01T00:00:00Z",
                "2024-02-01T00:01:00Z",
                "2024-02-01T00:03:00Z",
                "2024-03-01T00:02:00Z",
                "2024-03-01T00:00:00Z",
                "2024-03-01T00:01:00Z",
                "2024-03-01T00:03:00Z",
                "2024-03-02T00:00:00Z",
            ],
        }
    )

    cleaned, exclusions, removed = _purge_temporal_boundary_overlaps(
        manifest,
        time_col="timestamp",
        is_in_time=False,
        max_overlap_seconds=180,
    )

    assert removed == {"train": 2, "val": 3, "test": 2}
    assert {row["reason"] for row in exclusions} == {
        "overlapping_temporal_boundary_embargo"
    }
    assert {row["boundary_overlap_seconds"] for row in exclusions} == {120.0}
    _validate_manifest(
        cleaned,
        id_col="sample_id",
        time_col="timestamp",
        is_in_time=False,
    )


def test_s1_in_time_split_uses_date_blocks() -> None:
    base = pd.DataFrame(
        {
            "sample_id": list(range(1, 11)),
            "label": [0, 1] * 5,
            "period": ["M-2022-6"] * 10,
            "timestamp": [
                "2022-06-01",
                "2022-06-01",
                "2022-06-02",
                "2022-06-02",
                "2022-06-03",
                "2022-06-03",
                "2022-06-04",
                "2022-06-04",
                "2022-06-05",
                "2022-06-05",
            ],
        }
    )
    spec = SplitSpec(
        protocol_id="S1_in_time",
        config_id="S1-test",
        train_periods=["M-2022-6"],
        val_periods=["M-2022-6"],
        test_periods=["M-2022-6"],
        is_in_time=True,
        train_frac=0.6,
        val_frac=0.2,
        test_frac=0.2,
    )

    manifest = _build_manifest(
        base,
        spec=spec,
        seed=42,
        id_col="sample_id",
        label_col="label",
        period_col="period",
        time_col="timestamp",
        dataset_id="synthetic",
    )
    manifest = manifest.rename(columns={"sample_id": "sample_id", "label": "label", "timestamp": "timestamp"})

    train_dates = set(pd.to_datetime(manifest[manifest["role"] == "train"]["timestamp"]).dt.normalize())
    val_dates = set(pd.to_datetime(manifest[manifest["role"] == "val"]["timestamp"]).dt.normalize())
    test_dates = set(pd.to_datetime(manifest[manifest["role"] == "test"]["timestamp"]).dt.normalize())

    assert train_dates and val_dates and test_dates
    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)
    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)


def test_manifest_role_caps_are_deterministic_and_preserve_roles() -> None:
    manifest = pd.DataFrame(
        {
            "sample_id": range(60),
            "label": [0, 1] * 30,
            "role": ["train"] * 20 + ["val"] * 20 + ["test"] * 20,
        }
    )
    caps = {"train": 10, "val": 8, "test": 6}

    first = _cap_manifest_roles(
        manifest,
        role_caps=caps,
        label_col="label",
        seed=42,
    )
    second = _cap_manifest_roles(
        manifest,
        role_caps=caps,
        label_col="label",
        seed=42,
    )

    pd.testing.assert_frame_equal(first, second)
    assert first.groupby("role").size().to_dict() == {
        "test": 6,
        "train": 10,
        "val": 8,
    }
    assert first.groupby("role")["label"].nunique().eq(2).all()


def test_manifest_role_caps_reserve_rare_classes() -> None:
    rows = []
    sample_id = 0
    for role in ("train", "val", "test"):
        for label, count in ((0, 100), (1, 3), (2, 1)):
            for _ in range(count):
                rows.append({"sample_id": sample_id, "label": label, "role": role})
                sample_id += 1
    manifest = pd.DataFrame(rows)

    capped = _cap_manifest_roles(
        manifest,
        role_caps={"train": 10, "val": 10, "test": 10},
        label_col="label",
        seed=42,
        min_per_class=1,
    )

    assert capped.groupby("role").size().eq(10).all()
    assert capped.groupby("role")["label"].nunique().eq(3).all()


def test_explanation_manifest_samples_before_proportional_role_cap() -> None:
    manifest = pd.DataFrame(
        {
            "sample_id": range(36),
            "label": ([0] * 10 + [1] * 2) * 3,
            "role": ["train"] * 12 + ["val"] * 12 + ["test"] * 12,
        }
    )

    sampled = _sample_explanation_manifest(
        manifest,
        n_per_class=4,
        label_col="label",
        seed=42,
    )

    counts = sampled.groupby(["role", "label"]).size().to_dict()
    assert counts == {
        ("test", 0): 4,
        ("test", 1): 2,
        ("train", 0): 4,
        ("train", 1): 2,
        ("val", 0): 4,
        ("val", 1): 2,
    }
    assert not sampled["sample_id"].duplicated().any()


def test_shap_budget_sidecar_gate_rejects_insufficient_role_support(tmp_path) -> None:
    sidecar = tmp_path / "case.explain.parquet"
    pd.DataFrame(
        {
            "sample_id": range(9),
            "label": [0] * 9,
            "role": ["test"] * 9,
        }
    ).to_parquet(sidecar, index=False)

    with pytest.raises(ValueError, match="at least 10 are required"):
        _validate_shap_budget_sidecars(
            {("S1-case", 42): sidecar},
            analysis={
                "enabled": True,
                "budgets": [5, 10],
                "cases": [
                    {
                        "config_id": "S1-case",
                        "seed": 42,
                        "role": "test",
                    }
                ],
            },
        )
