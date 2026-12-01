from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.cli.run_stats import _build_class_drift_associations


def test_class_drift_association_links_target_manifest_and_class(tmp_path: Path) -> None:
    table_dir = tmp_path / "results" / "tables"
    table_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"run_id": "run-a", "manifest": "/splits/a.csv"},
            {"run_id": "run-b", "manifest": "/splits/b.csv"},
        ]
    ).to_csv(table_dir / "predictive_metrics.csv", index=False)

    drift_rows = []
    stability_rows = []
    predictive_rows = []
    for cluster in range(3):
        run_a = f"run-a-{cluster}"
        run_b = f"run-b-{cluster}"
        manifest_b = f"/splits/b-{cluster}.csv"
        predictive_rows.extend(
            [
                {"run_id": run_a, "manifest": f"/splits/a-{cluster}.csv"},
                {"run_id": run_b, "manifest": manifest_b},
            ]
        )
        for class_id in range(25):
            psi = class_id / 25.0 + cluster * 0.001
            drift_rows.extend(
                [
                    {
                        "manifest": manifest_b,
                        "class_id": class_id,
                        "feature": "PSIZE_BIN1",
                        "feature_category": "packet_size_volume",
                        "psi": psi,
                    },
                    {
                        "manifest": manifest_b,
                        "class_id": class_id,
                        "feature": "IPT_BIN1",
                        "feature_category": "timing_interarrival",
                        "psi": psi * 0.5,
                    },
                ]
            )
            stability_rows.append(
                {
                    "dataset_id": "toy",
                    "protocol_id": "S2_forward_time",
                    "model_name": "rf",
                    "method": "shap",
                    "class_id": class_id,
                    "run_id_t1": f"{run_b}::train",
                    "run_id_t2": f"{run_b}::test",
                    "edi": psi,
                }
            )

    pd.DataFrame(predictive_rows).to_csv(
        table_dir / "predictive_metrics.csv", index=False
    )

    pd.DataFrame(drift_rows).to_csv(table_dir / "class_feature_drift.csv", index=False)
    category, feature = _build_class_drift_associations(
        output_root=tmp_path,
        stability_df=pd.DataFrame(stability_rows),
    )

    assert not category.empty
    assert not feature.empty
    packet = category[category["feature_category"] == "packet_size_volume"].iloc[0]
    assert packet["n"] == 75
    assert packet["n_run_pairs"] == 3
    assert np.isclose(packet["spearman_rho"], 1.0)
    assert pd.isna(packet["rho_ci_low"])
    assert pd.isna(packet["rho_ci_high"])
    assert packet["n_bootstrap_valid"] == 0

    # A later endpoint's train/test PSI is not the PSI of two test endpoints.
    for protocol, endpoint_a in (
        ("S1_in_time", "run-a-0::test"),
        ("S3_rolling_window", "run-a-0::test"),
        ("S2_forward_time", "run-a-0::train"),
    ):
        invalid = pd.DataFrame(stability_rows)
        invalid["protocol_id"] = protocol
        invalid["run_id_t1"] = endpoint_a
        category_invalid, feature_invalid = _build_class_drift_associations(
            output_root=tmp_path, stability_df=invalid,
        )
        assert category_invalid.empty and feature_invalid.empty

    mixed = pd.concat([pd.DataFrame(stability_rows), invalid], ignore_index=True)
    mixed_category, _ = _build_class_drift_associations(
        output_root=tmp_path, stability_df=mixed,
    )
    pd.testing.assert_frame_equal(category, mixed_category)
