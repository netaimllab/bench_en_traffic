from __future__ import annotations

import pandas as pd

from src.stats.model_comparisons import (
    aggregate_configuration_pairs,
    paired_model_comparisons,
)


def _rows() -> pd.DataFrame:
    rows = []
    for config_index in range(1, 5):
        for model_name, offset in (("m1", 0.0), ("m2", 0.2)):
            for seed in (1, 2, 3):
                for class_id in (0, 1):
                    rows.append(
                        {
                            "method": "shap",
                            "protocol_id": "S2_forward_time",
                            "pair_type": "train_vs_test",
                            "model_name": model_name,
                            "class_id": class_id,
                            "seed_pair": str(seed),
                            "config_id_t1": f"c{config_index}",
                            "config_id_t2": f"c{config_index}",
                            "run_id_t1": f"c{config_index}_{model_name}_{seed}_train",
                            "run_id_t2": f"c{config_index}_{model_name}_{seed}_test",
                            "edi": 0.01 * config_index + 0.001 * seed + 0.002 * class_id + offset,
                        }
                    )
    return pd.DataFrame(rows)


def test_configuration_aggregation_does_not_count_classes_as_replicates() -> None:
    aggregated = aggregate_configuration_pairs(_rows(), metric_col="edi")
    assert len(aggregated) == 8
    assert set(aggregated["n_run_pairs"]) == {3}
    assert set(aggregated["n_measurement_rows"]) == {6}


def test_model_comparison_uses_four_configuration_pairs() -> None:
    result = paired_model_comparisons(_rows(), metric_col="edi")
    assert len(result) == 1
    row = result.iloc[0]
    assert row["inference_unit"] == "none_independence_not_established"
    assert row["support_matching"] == "pairwise_common_class_within_seed_pair"
    assert int(row["n_configuration_pairs"]) == 4
    assert int(row["min_common_classes_per_seed_pair"]) == 2
    assert pd.isna(row["perm_p"])
    assert row["reporting_status"].startswith("descriptive_only")
    assert float(row["paired_rank_biserial"]) == -1.0


def test_model_comparison_excludes_classes_missing_from_one_model() -> None:
    rows = _rows()
    extras = rows.loc[
        rows["model_name"].eq("m2") & rows["class_id"].eq(0)
    ].copy()
    extras["class_id"] = 99
    extras["edi"] = 99.0
    result = paired_model_comparisons(
        pd.concat([rows, extras], ignore_index=True), metric_col="edi"
    )
    row = result.iloc[0]
    assert float(row["mean_difference_a_minus_b"]) == -0.2
    assert int(row["max_common_classes_per_seed_pair"]) == 2


def test_shared_endpoint_triangle_cannot_create_inferential_evidence() -> None:
    rows = []
    for a, b in ((1, 2), (1, 3), (2, 3)):
        for model, value in (("m1", 0.1), ("m2", 0.3)):
            for seed in (1, 2, 3):
                for cls in range(100):
                    rows.append({
                        "method": "shap", "protocol_id": "S3_rolling_window",
                        "pair_type": "cross_period", "model_name": model,
                        "class_id": cls, "seed_pair": str(seed),
                        "config_id_t1": f"c{a}", "config_id_t2": f"c{b}",
                        "run_id_t1": f"c{a}_{model}_{seed}",
                        "run_id_t2": f"c{b}_{model}_{seed}", "edi": value,
                    })
    result = paired_model_comparisons(pd.DataFrame(rows), metric_col="edi")
    row = result.iloc[0]
    assert int(row["n_configuration_pairs"]) == 3
    assert abs(float(row["mean_difference_a_minus_b"]) + 0.2) < 1e-12
    p_columns = [column for column in result if column.endswith("_p") or "holm" in column]
    assert p_columns and result[p_columns].isna().all().all()
    assert row["permutation_mode"] == "not_performed"
    assert row["inference_unit"] == "none_independence_not_established"
