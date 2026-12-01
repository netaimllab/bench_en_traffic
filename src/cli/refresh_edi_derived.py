from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.cli.analyze_rf_ablation import build_rf_ablation_tables
from src.cli.run_ensemble_diagnostics import build_ensemble_stability_association
from src.common.config import read_yaml
from src.common.io import read_table, write_table


def refresh(config_path: str | Path) -> None:
    experiment = read_yaml(config_path)
    output_root = Path(experiment["output_root"]).resolve()
    tables = output_root / "results" / "tables"
    stability = read_table(tables / "stability_metrics.csv")

    diagnostics_path = tables / "ensemble_diagnostics.csv"
    if diagnostics_path.exists():
        try:
            diagnostics = read_table(diagnostics_path)
        except pd.errors.EmptyDataError:
            diagnostics = pd.DataFrame()
        linked, association = build_ensemble_stability_association(
            diagnostics, stability
        )
        write_table(linked, tables / "ensemble_dispersion_stability.csv")
        write_table(association, tables / "ensemble_dispersion_edi_association.csv")

    rf_cfg = experiment.get("rf_ablation", {}) or {}
    if rf_cfg:
        predictive = read_table(tables / "predictive_metrics.csv")
        diagnostics = read_table(diagnostics_path)
        summary, edi_contrasts, performance_contrasts = build_rf_ablation_tables(
            predictive,
            stability,
            diagnostics,
            baseline_model_id=str(rf_cfg.get("baseline_model_id", "rf_baseline")),
        )
        write_table(summary, tables / "rf_ablation_summary.csv")
        write_table(edi_contrasts, tables / "rf_ablation_edi_contrasts.csv")
        write_table(
            performance_contrasts,
            tables / "rf_ablation_performance_contrasts.csv",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh EDI-dependent derived tables")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    refresh(args.config)


if __name__ == "__main__":
    main()
