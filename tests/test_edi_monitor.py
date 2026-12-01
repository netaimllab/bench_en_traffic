from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.monitor.edi_monitor import (
    build_evaluation_rows,
    calibrate_thresholds,
    run_monitor,
    select_calibration_rows,
)


def _row(
    *,
    config: str,
    protocol: str,
    model: str,
    edi: float,
    run_a: str,
    run_b: str,
    class_id: int,
) -> dict[str, object]:
    return {
        "dataset_id": "toy",
        "protocol_id": protocol,
        "model_name": model,
        "method": "shap",
        "edi": edi,
        "pair_type": (
            "within_period_cross_seed" if protocol == "S1_in_time" else "train_vs_test"
        ),
        "config_id_t1": config,
        "config_id_t2": config,
        "run_id_t1": run_a,
        "run_id_t2": run_b,
        "class_id": class_id,
    }


def _monitor_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, offset in (("rf", 0.0), ("xgb", 0.05)):
        for class_id, edi in enumerate((0.10, 0.20, 0.30, 0.40)):
            rows.append(
                _row(
                    config="S1-cal",
                    protocol="S1_in_time",
                    model=model,
                    edi=edi + offset,
                    run_a=f"{model}-cal-1",
                    run_b=f"{model}-cal-2",
                    class_id=class_id,
                )
            )
        for class_id, edi in enumerate((0.12, 0.18, 0.28, 0.42)):
            rows.append(
                _row(
                    config="S1-val",
                    protocol="S1_in_time",
                    model=model,
                    edi=edi + offset,
                    run_a=f"{model}-val-1",
                    run_b=f"{model}-val-2",
                    class_id=class_id,
                )
            )
        for class_id, edi in enumerate((0.25, 0.45, 0.60, 0.75)):
            rows.append(
                _row(
                    config="S2-shift",
                    protocol="S2_forward_time",
                    model=model,
                    edi=edi + offset,
                    run_a=f"{model}-s2-train",
                    run_b=f"{model}-s2-test",
                    class_id=class_id,
                )
            )
    return pd.DataFrame(rows)


def test_calibration_uses_declared_s1_config_only() -> None:
    df = _monitor_frame()
    calibration = select_calibration_rows(df, config_ids=["S1-cal"])
    assert set(calibration["config_id_t1"]) == {"S1-cal"}
    assert set(calibration["pair_type"]) == {"within_period_cross_seed"}

    thresholds = calibrate_thresholds(
        calibration,
        percentiles=[60, 80, 95],
        calibration_config_ids=["S1-cal"],
    )
    assert len(thresholds) == 6
    assert set(thresholds["percentile"]) == {60.0, 80.0, 95.0}
    assert set(thresholds["n_calibration"]) == {4}


def test_monitor_writes_disjoint_threshold_sweep_outputs(tmp_path: Path) -> None:
    stability_path = tmp_path / "stability_metrics.csv"
    output_path = tmp_path / "edi_monitor_alerts.csv"
    _monitor_frame().to_csv(stability_path, index=False)

    alerts = run_monitor(
        stability_path,
        percentiles=[60, 80, 95],
        calibration_config_ids=["S1-cal"],
        validation_config_ids=["S1-val"],
        evaluation_config_ids=["S2-shift"],
        output_path=output_path,
    )

    assert output_path.exists()
    assert (tmp_path / "edi_monitor_thresholds.csv").exists()
    exceedance_path = tmp_path / "edi_monitor_benchmark_exceedance.csv"
    assert exceedance_path.exists()
    assert set(alerts["evaluation_scope"]) == {"baseline_validation", "temporal_shift"}
    assert set(alerts["percentile"]) == {60.0, 80.0, 95.0}
    assert set(alerts["config_id"]) == {"S1-val", "S2-shift"}
    assert "alerts_per_100_class_window_pairs" in alerts.columns

    exceedance = pd.read_csv(exceedance_path)
    assert "baseline_validation_exceedance_rate" in exceedance.columns
    assert "temporal_shift_exceedance_rate" in exceedance.columns
    assert "baseline_validation_alerts_per_100_pairs" in exceedance.columns
    assert "temporal_shift_alerts_per_100_pairs" in exceedance.columns
    prohibited = ("precision", "recall", "specificity", "protocol_proxy", "_f1")
    assert not any(token in column.lower() for column in exceedance for token in prohibited)
    assert exceedance["interpretation"].str.contains("no operational incident labels").all()
    for frame in (alerts, exceedance):
        ci_columns = [column for column in frame if "_ci_" in column]
        assert ci_columns and frame[ci_columns].isna().all().all()
        assert frame["reporting_status"].str.startswith("descriptive_only").all()


def test_monitor_rejects_run_overlap() -> None:
    df = _monitor_frame()
    calibration = select_calibration_rows(df, config_ids=["S1-cal"])
    overlapping = df.copy()
    overlapping.loc[
        overlapping["config_id_t1"] == "S1-val", "run_id_t1"
    ] = "rf-cal-1"

    with pytest.raises(ValueError, match="reuse trained runs"):
        build_evaluation_rows(
            overlapping,
            calibration_df=calibration,
            validation_config_ids=["S1-val"],
            evaluation_config_ids=["S2-shift"],
        )


def test_monitor_requires_distinct_configuration_sets(tmp_path: Path) -> None:
    stability_path = tmp_path / "stability_metrics.csv"
    _monitor_frame().to_csv(stability_path, index=False)
    with pytest.raises(ValueError, match="must be disjoint"):
        run_monitor(
            stability_path,
            calibration_config_ids=["S1-cal"],
            validation_config_ids=["S1-cal"],
        )
