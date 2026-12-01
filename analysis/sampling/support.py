"""Compare protocol contrasts at different minimum numbers of correctly classified flows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR = ["dataset_id", "model_name", "protocol_id", "config_id_t1", "config_id_t2",
        "seed_t1", "seed_t2", "run_id_t1", "run_id_t2"]
KEY = PAIR + ["class_id"]
PROT = ["S2_forward_time", "S3_rolling_window"]
YEAR = ["tls_year22", "quicext25"]
SCORES = ["edi", "rank_only"]


def load():
    ledger = ROOT / "evidence/coverage/class_pair_population_coverage.csv"
    grid = pd.read_csv(ledger)
    files = [ledger]
    frames = []
    for dataset in YEAR + ["quic22"]:
        path = ROOT / ("evidence/core/" + dataset
                       + "_ediq95/results/tables/stability_metrics.csv")
        files.append(path)
        scores = pd.read_csv(path).query("method == 'shap'").copy()
        scores["rank_only"] = ((1 - scores.tko_at_10) + (1 - scores.spearman_rho) / 2) / 2
        frames.append(scores[KEY + SCORES + ["n_class_t1", "n_class_t2"]])
    source = pd.concat(frames)
    joined = grid.merge(source, on=KEY, how="outer", validate="one_to_one",
                        suffixes=("_ledger", ""), indicator=True)
    assert len(joined) == 12600 and len(source) == 11835
    present = joined.measurement_status.eq("observed")
    assert present.equals(joined._merge.eq("both"))
    assert joined._merge.ne("right_only").all()
    for col in ["edi", "n_class_t1", "n_class_t2"]:
        assert np.allclose(joined.loc[present, col], joined.loc[present, col + "_ledger"],
                           rtol=0, atol=1e-11)
    assert joined[SCORES].notna().all(axis=1).equals(present)
    assert (joined.loc[present, SCORES].ge(0) & joined.loc[present, SCORES].le(1)).all().all()
    assert (joined.support_min.ge(1)).equals(present)
    assert (joined.loc[present, ["n_class_t1", "n_class_t2"]].min(axis=1)
            == joined.loc[present, "support_min"]).all()
    assert joined.groupby(PAIR).size().eq(50).all()
    assert not ((joined.dataset_id == "quic22") & (joined.protocol_id == PROT[1])).any()
    return joined, {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def compute(g, floor, fixed):
    valid = g.support_min.ge(floor)
    if fixed:
        valid = valid.groupby([g.model_name, g.class_id]).transform("all")
    q = g.copy()
    q[SCORES] = q[SCORES].where(valid, axis=0)
    pairs = q.groupby(PAIR, as_index=False).agg(
        classes=("edi", "count"), edi=("edi", "mean"), rank_only=("rank_only", "mean"))
    assert pairs.groupby(["model_name", "protocol_id"]).size().eq(9).all()
    assert pairs.groupby(PAIR[:5]).size().eq(3).all()
    stats = []
    for model in [*sorted(g.model_name.unique()), "ALL"]:
        p = pairs if model == "ALL" else pairs[pairs.model_name == model]
        s = {"dataset": g.dataset_id.iloc[0], "model": model, "panel": "fixed" if fixed else "available",
             "floor": floor, "expected_pairs_per_protocol": len(p)//2}
        for protocol in PROT:
            name = protocol[:2]
            part = p[p.protocol_id == protocol]
            s[name + "_pairs"] = int(part.classes.gt(0).sum())
            s[name + "_rows"] = int(part.classes.sum())
        for score in SCORES:
            means = p.groupby("protocol_id")[score].mean()
            s[score] = None if p.classes.eq(0).any() else float(means[PROT[1]] - means[PROT[0]])
        stats.append(s)
    return stats, pairs.assign(panel=stats[0]["panel"], floor=floor)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    data, hashes = load()
    assert data.model_name.nunique() == 4
    results, details = [], []
    for dataset in YEAR:
        g = data[data.dataset_id.eq(dataset) & data.protocol_id.isin(PROT)]
        assert len(g) == 3600 and g.groupby(["model_name", "class_id"]).size().eq(18).all()
        for floor in [1, 10, 20, 50]:
            for fixed in [False, True]:
                stats, pairs = compute(g, floor, fixed)
                results.extend(stats)
                details.append(pairs)
    summary = pd.DataFrame(results)
    benchmark = summary[summary.model.eq("ALL") & summary.floor.eq(1) & summary.panel.eq("available")]
    for dataset, (edi, rank) in zip(YEAR, [(0.07585, 0.0684), (0.09118, 0.0898)]):
        base = benchmark.set_index("dataset").loc[dataset]
        assert abs(base.edi - edi) < 0.000005 and abs(base.rank_only - rank) < 0.00005
    summary.to_csv(out/"contrasts.csv", index=False, float_format="%.12g", na_rep="NA")
    pd.concat(details).to_csv(out/"pairs.csv", index=False, float_format="%.12g", na_rep="NA")
    (out/"input_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(summary.query("model=='ALL'").drop(columns=["model","expected_pairs_per_protocol"]).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
