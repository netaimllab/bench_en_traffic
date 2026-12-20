"""Read fitted SHAP and matched PSI checkpoints; export aggregate statistics only."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_record(folder, key):
    meta = json.loads((folder / (key + ".done.json")).read_bytes())
    digest = meta["compressed_sha256"]
    require(len(digest) == 64 and digest.isalnum(), "Invalid shard name")
    blob = (folder / (digest + ".json.gz")).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, "Compressed checksum mismatch")
    raw = gzip.decompress(blob)
    require(hashlib.sha256(raw).hexdigest() == meta["raw_sha256"], "Decoded checksum mismatch")
    record = json.loads(raw)
    require(record["key"] == key and record["identity"] == meta["identity"], "Wrong shard")
    return record["result"]


def class_psi(folder, cls, categories, row):
    data = read_record(folder, f"class_{cls:02}")
    ledger = data["ledger"]
    require(data["class_id"] == cls and ledger["class_id"] == cls, "Class mismatch")
    require(ledger["n_correct_train"] == row.n_class_t1 and
            ledger["n_correct_test"] == row.n_class_t2 and
            abs(ledger["edi"] - row.edi) < 1e-9, "Attribution and PSI populations differ")
    primary, = [b for b in data["baselines"] if (b["representation"], b["rule"],
                b["bins"], b["policy"], b["cohort"]) ==
                ("transformed", "legacy", 10, "reestimated", "correct")]
    require(primary["status"] == "computed", "Unavailable primary PSI")
    values = np.asarray(primary["psi"], float)
    result = {}
    for cat, label in [("packet_size_volume", "size"), ("timing_interarrival", "timing")]:
        selected = values[(categories == cat) & np.isfinite(values)]
        require(selected.size > 0, "Undefined category")
        result[label] = float(selected.mean())
    return result


def components(x, y, ref):
    a, b = np.abs(x).mean(axis=0), np.abs(y).mean(axis=0)
    top = [set(np.argsort(-v)[:10]) for v in (a, b)]
    tko = len(top[0] & top[1]) / 10
    rho = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else 0
    sx, sy = x.mean(axis=0), y.mean(axis=0)
    mask = np.maximum(abs(sx), abs(sy)) >= 1e-6
    agreement = (np.sign(sx[mask]) == np.sign(sy[mask])).mean() if mask.any() else 1
    w = np.mean([wasserstein_distance(u, v) for u, v in zip(x.T, y.T, strict=True)])
    edi = (1 - tko + (1 - rho) / 2 + 1 - agreement + min(1, w/ref)) / 4
    return [tko, rho, agreement, w, edi]


def local(folder, suffix):
    data = np.load(folder / f"local_shap{suffix}.npy", allow_pickle=False)
    ids = pd.read_csv(folder / f"local_shap_meta{suffix}.csv", dtype={"sample_id": str})
    require(len(data) == len(ids) and ids.sample_id.is_unique, "Sample alignment")
    require(np.isfinite(data).all(), "Nonfinite SHAP")
    return data, ids


def frozen(root, dataset, psi):
    table = root / "results/tables"
    scores = pd.read_csv(table / "stability_metrics.csv")
    s2 = scores.loc[(scores.method == "shap") & (scores.protocol_id == "S2_forward_time")]
    for run, rows in s2.groupby("run_id_t1"):
        rid = run.removesuffix("::train")
        require((rows.run_id_t2 == rid + "::test").all(), "Inconsistent run")
        folder = root / "results/checkpoints/explanations" / rid
        train, a = local(folder, "_train")
        test, b = local(folder, "")
        split = root / "splits" / dataset / "S2_forward_time" / (
            f"{rows.config_id_t1.iloc[0]}__seed{rows.seed_t1.iloc[0]}.csv")
        m = pd.read_csv(split, usecols=["role", "sample_id"], dtype=str)
        fitted = set(m.sample_id[m.role.eq("train")])
        require(fitted and not b.sample_id.isin(fitted).any(), "Check training membership")
        inside = a.sample_id.isin(fitted).to_numpy()
        correct_a, correct_b = a.label.eq(a.y_pred), b.label.eq(b.y_pred)
        if psi:
            categories = np.asarray(read_record(psi / rid, "complete")["categories"])
        for row in rows.itertuples():
            cls = int(row.class_id)
            source = (correct_a & a.label.eq(cls)).to_numpy()
            target = (correct_b & b.label.eq(cls)).to_numpy()
            require(source.sum() == row.n_class_t1 and target.sum() == row.n_class_t2, "Support")
            old = components(train[source], test[target], row.w1_ref95)
            require(np.allclose(old, [row.tko_at_10, row.spearman_rho, row.sign_stability,
                    row.w1_shift, row.edi], atol=1e-9, rtol=0), f"Baseline mismatch: {rid} {cls} {old}")
            new = train[source & ~inside]
            record = dict(dataset=dataset, run=rid, label=cls, n_original=len(train[source]),
                          n_retained=len(new), n_target=int(target.sum()), original=old[-1])
            if len(new):
                change = components(new, test[target], row.w1_ref95)
                record.update(excluded_edi=change[-1], excluded_tko=change[0])
            if psi:
                record.update(class_psi(psi / rid, cls, categories, row))
            yield record


def example(root):
    """Calculate mean absolute SHAP values for appnexus (TLS label 0)."""
    for window in ("w03", "w05"):
        for seed in (42, 456, 2026):
            rid = f"tls_year22_S3-TLS-CLEAN-{window}__seed{seed}_random_forest_{seed}"
            folder = root / "results/checkpoints/explanations" / rid
            x, meta = local(folder, "")
            selected = x[meta.label.eq(0) & meta.y_pred.eq(0)]
            g = pd.read_csv(folder / "global_shap_abs.csv").set_index("class_id").loc[0]
            weights = np.abs(selected).mean(axis=0)
            require(len(selected) == g.n_samples and
                    np.allclose(weights, g.drop("n_samples"), rtol=0, atol=1e-12), "Ranking mismatch")
            for i, name in enumerate(g.drop("n_samples").index):
                yield dict(window=window, seed=seed, feature=name, mean_abs=weights[i], n=len(selected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Calibrated results directory containing *_ediq95")
    parser.add_argument("--psi", type=Path, help="Optional matched PSI checkpoint root")
    parser.add_argument("--example", action="store_true", help="Extract the TLS rankings for Figure 5")
    parser.add_argument("--dataset", choices=["tls_year22", "quicext25", "quic22"])
    args = parser.parse_args()
    if args.example:
        rows = list(example(args.root / "tls_year22_ediq95"))
    elif args.dataset:
        rows = list(frozen(args.root / (args.dataset + "_ediq95"), args.dataset, args.psi))
    else:
        parser.error("Specify --example or --dataset")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
