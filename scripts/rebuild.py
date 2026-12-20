"""Rebuild the tables, flow-count comparisons and figures from saved results."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_tables import build
from plot_core import build_displays
from sensitivity import build as build_sensitivity

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
OUT = ROOT / "build"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagrams", action="store_true", help="Also compile Figures 2-3 with pdflatex")
    parser.add_argument("--out", type=Path, default=OUT, help="Directory for the rebuilt tables and figures")
    args = parser.parse_args()
    out = args.out.resolve()
    subprocess.run([sys.executable, ROOT / "scripts/verify.py"], check=True)
    tables, figures = out / "tables", out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    build(evidence_root=E / "core", monitor_root=E / "monitor", output_dir=tables)
    subprocess.run([sys.executable, ROOT / "analysis/sampling/support.py",
                    "--out", out / "support"], check=True)
    for name in ("pairs.csv", "contrasts.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / "support" / name),
                                      pd.read_csv(E / "sampling" / name), atol=1e-10, rtol=1e-10)
    pilot = E / "common_output"
    approximation = pd.read_json(pilot / "approximation_comparisons.json")
    selected = approximation[approximation.comparison.eq("budget_4_to_16")]
    agreement = selected.groupby("model").tko.agg(
        comparisons="size", agree=lambda a: (a >= .90).sum())
    screens = pd.DataFrame(json.loads((pilot / "engineering_screens.json").read_text())).set_index("model")
    rank = pd.read_json(pilot / "aggregate_rank_scores.json").pivot(
        index=["model", "seed"], columns="cycles", values="mean_rank_score")
    change = (rank[16] - rank[4]).abs().groupby(level=0).max()
    ranges = rank[16].groupby(level=0).agg(lambda a: a.max() - a.min())
    if not (np.allclose(agreement.agree / agreement.comparisons,
                        screens.fraction_tko_at_least_0_9.reindex(agreement.index), atol=1e-12, rtol=0)
            and np.allclose(change, screens.maximum_aggregate_budget_change.reindex(change.index),
                            atol=1e-10, rtol=0)
            and np.allclose(ranges, screens.aggregate_seed_range_at_16.reindex(ranges.index),
                            atol=1e-10, rtol=0)):
        raise ValueError("Common-output ranking agreement differs from the saved results.")
    fixed = approximation[approximation.comparison.eq("seed_pairs_at_16")]
    seeds = fixed.groupby("model").tko.agg(
        seed_pairs_16="size", seed_agree_16=lambda a: (a >= .90).sum())
    if not seeds.index.equals(agreement.index) or not seeds.seed_pairs_16.eq(24).all():
        raise ValueError("Incomplete seed comparisons at 16 cycles")
    agreement.join(seeds).join(screens).to_csv(tables / "common_output_pilot.csv")
    draws = pd.read_csv(E / "sampling/replicate_contrasts.csv")
    summaries = pd.read_csv(E / "sampling/resampling_summary.csv")
    if len(summaries) != 100 or len(draws) != 4000:
        raise ValueError("incomplete resampling data")
    for row in summaries.itertuples(index=False):
        group = draws[(draws.dataset == row.dataset) & (draws.model == row.model) & (draws.score == row.score)]
        if row.comparison == "paired_budget_change":
            paired = group.pivot(index="replicate", columns="budget", values="contrast")
            v = paired[10] - paired[5]
        else:
            v = group[group.budget == int(row.budget)][row.comparison]
        observed = [len(v), v.min(), v.quantile(.05), v.median(), v.quantile(.95), v.max(), (v > 0).mean()]
        expected = [row.draws, row.minimum, row.p05, row.median, row.p95, row.maximum, row.fraction_positive]
        if not np.allclose(observed, expected, atol=1e-10, rtol=0):
            raise ValueError("The resampling summary differs from the individual draws.")
    subprocess.run([sys.executable, ROOT / "figures/motivation.py", "--output",
                    figures / "Figure_1.pdf"], check=True)
    build_sensitivity(out)
    build_displays(out)
    if args.diagrams:
        if not shutil.which("pdflatex"):
            parser.error("--diagrams requires pdflatex with TikZ, standalone and newtx")
        for n in (2, 3):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            str(ROOT / "figures" / f"Figure_{n}.tex")], cwd=figures, check=True,
                           stdout=subprocess.DEVNULL)
    print(f"Rebuilt tables and figures in {out}")


if __name__ == "__main__":
    main()
