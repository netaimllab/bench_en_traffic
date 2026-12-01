from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys

import pandas as pd

from src.cli.stage_edi_recalibration import stage


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stage_can_inherit_audited_sanity_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    calibration = tmp_path / "calibration"
    sanity = tmp_path / "sanity"
    target = tmp_path / "target"
    for root in (source, calibration):
        (root / "results" / "tables").mkdir(parents=True)
    (source / "results" / "checkpoints" / "explanations").mkdir(parents=True)
    (source / "splits").mkdir()
    (sanity / "results" / "tables").mkdir(parents=True)
    (sanity / "provenance").mkdir(parents=True)

    stability = pd.DataFrame(
        [
            {
                "dataset_id": "tls_year22",
                "method": "shap",
                "protocol_id": "S1_in_time",
                "pair_type": "within_period_cross_seed",
                "config_id_t1": "S1-TLS-primary",
                "config_id_t2": "S1-TLS-primary",
                "w1_shift": 0.5,
            }
        ]
    )
    stability.to_csv(source / "results" / "tables" / "stability_metrics.csv", index=False)
    stability.to_csv(calibration / "results" / "tables" / "stability_metrics.csv", index=False)
    pd.DataFrame([{"run_id": "stale"}]).to_csv(
        source / "results" / "tables" / "sanity_checks.csv", index=False
    )
    expected_sanity = sanity / "results" / "tables" / "sanity_checks.csv"
    pd.DataFrame([{"run_id": "audited", "value": 1.0}]).to_csv(
        expected_sanity, index=False
    )
    (sanity / "provenance" / "run_status.txt").write_text("status=0\n")
    (sanity / "provenance" / "sanity_audit.json").write_text(
        '{"status":"passed"}\n'
    )

    metrics = tmp_path / "metrics.yaml"
    metrics.write_text(
        "\n".join(
            [
                "edi:",
                "  weights: [0.25, 0.25, 0.25, 0.25]",
                "  w1_reference_quantile: 0.95",
                "  w1_ref95_frozen_by_dataset:",
                "    tls_year22: 0.5",
                "  w1_reference_config_ids_by_dataset:",
                "    tls_year22: [S1-TLS-primary]",
            ]
        )
    )
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "\n".join(
            [
                "dataset_key: tls",
                f"output_root: '{target}'",
                f"metrics_config: '{metrics}'",
                "sanity:",
                "  max_runs: 1",
            ]
        )
    )

    report = stage(source, config, calibration, sanity)

    staged_sanity = target / "results" / "tables" / "sanity_checks.csv"
    assert staged_sanity.read_bytes() == expected_sanity.read_bytes()
    assert report["sanity_root"] == str(sanity.resolve())
    assert report["sanity_source_sha256"] == _sha256(expected_sanity)
    assert report["copied_sanity_provenance"] == [
        "run_status.txt",
        "sanity_audit.json",
    ]


def test_independent_audit_module_entry_point_is_importable() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.audit_edi_q95_recalibration", "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Audit isolated EDI q95 recalibration" in completed.stdout


def test_stage_does_not_require_sanity_when_phase_is_undeclared(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    tables = source / "results" / "tables"
    tables.mkdir(parents=True)
    (source / "results" / "checkpoints" / "explanations").mkdir(parents=True)
    (source / "splits").mkdir()
    pd.DataFrame(
        [
            {
                "dataset_id": "tls_year22",
                "method": "shap",
                "protocol_id": "S1_in_time",
                "pair_type": "within_period_cross_seed",
                "config_id_t1": "S1-TLS-primary",
                "config_id_t2": "S1-TLS-primary",
                "w1_shift": 0.5,
            }
        ]
    ).to_csv(tables / "stability_metrics.csv", index=False)
    metrics = tmp_path / "metrics.yaml"
    metrics.write_text(
        "\n".join(
            [
                "edi:",
                "  weights: [0.25, 0.25, 0.25, 0.25]",
                "  w1_reference_quantile: 0.95",
                "  w1_ref95_frozen_by_dataset:",
                "    tls_year22: 0.5",
                "  w1_reference_config_ids_by_dataset:",
                "    tls_year22: [S1-TLS-primary]",
            ]
        )
    )
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "\n".join(
            [
                "dataset_key: tls",
                f"output_root: '{target}'",
                f"metrics_config: '{metrics}'",
                "pipeline:",
                "  run_sanity: false",
            ]
        )
    )

    report = stage(source, config)

    assert report["sanity_enabled"] is False
    assert report["sanity_source_sha256"] is None
    assert not (target / "results" / "tables" / "sanity_checks.csv").exists()
