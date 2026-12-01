from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.cli.audit_revision_outputs import _audit_sanity_checks
from src.common.config import read_yaml


def audit_sanity_outputs(config_path: str | Path) -> dict[str, Any]:
    config = Path(config_path).resolve()
    experiment = read_yaml(config)
    output_root = Path(experiment["output_root"]).resolve()
    sanity_cfg = experiment.get("sanity", {}) or {}
    source_output_root = Path(
        sanity_cfg.get("source_output_root", output_root)
    ).resolve()
    predictive_path = (
        source_output_root / "results" / "tables" / "predictive_metrics.csv"
    )
    if not predictive_path.exists():
        raise FileNotFoundError(
            f"Source predictive metrics are missing: {predictive_path}"
        )

    predictive = pd.read_csv(predictive_path)
    sanity_report, issues = _audit_sanity_checks(
        output_root=output_root,
        predictive=predictive,
        experiment=experiment,
    )
    report = {
        "status": "failed" if issues else "passed",
        "issues": issues,
        "source_output_root": str(source_output_root),
        "sanity": sanity_report,
    }

    provenance = output_root / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    (provenance / "sanity_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if issues:
        raise RuntimeError("Sanity-output audit failed: " + "; ".join(issues))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate run coverage and permutation-importance randomization results"
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(audit_sanity_outputs(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
