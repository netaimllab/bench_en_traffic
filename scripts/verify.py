"""Check saved benchmark results using only the Python standard library."""
import csv
import gzip
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
# Counts: classifier runs, SHAP application comparisons, global PI comparisons.
COUNTS = {
    "tls_year22": (108, 5268, 72),
    "quicext25": (96, 4253, 60),
    "quic22": (48, 2314, 24),
}
# EDI and rank-only differences, each calculated from unrounded protocol means.
CONTRASTS = {
    "tls_year22": {"S1": (.06468642, .06257187), "S2": (.07585264, .06837878)},
    "quicext25": {"S1": (.05104960, .05780743), "S2": (.09117840, .08975718)},
}
# Flagged and total comparisons for held-out S1, then S2 and S3 combined.
FLAGS_80 = {
    "tls_year22": (145, 1181, 1522, 3502),
    "quicext25": (133, 536, 982, 3177),
    "quic22": (112, 574, 137, 1163),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def core(ds):
    p = E / "core" / (ds + "_ediq95") / "results" / "tables"
    performance = rows(p / "predictive_metrics.csv")
    data = rows(p / "stability_metrics.csv")
    shap = [r for r in data if r["method"] == "shap"]
    pi = [r for r in data if r["method"] == "permutation"]
    fits, nshap, npi = COUNTS[ds]
    require((len(performance), len({r["run_id"] for r in performance}), len(shap), len(pi))
            == (fits, fits, nshap, npi), f"{ds}: counts")
    primary = [r for r in shap if r["protocol_id"].startswith("S1")
               and r["config_id_t1"].endswith("primary")]
    scale = st.quantiles([float(r["w1_shift"]) for r in primary], n=100, method="inclusive")[94]
    pair = defaultdict(list)
    for r in shap + pi:
        rank = .75 - .5 * float(r["tko_at_10"]) - .25 * float(r["spearman_rho"])
        if r["method"] == "shap":
            score = (2 * rank + 1 - float(r["sign_stability"])
                     + min(1., float(r["w1_shift"]) / scale)) / 4
            require(math.isclose(score, float(r["edi"]), abs_tol=1e-12), f"{ds}: SHAP EDI")
            key = tuple(r[k] for k in ("protocol_id", "model_name", "run_id_t1", "run_id_t2"))
            pair[key].append((score, rank))
        else:
            require(math.isclose(rank, float(r["edi_pi"]), abs_tol=1e-12), f"{ds}: PI EDI")
    for i, metric in enumerate(("EDI", "rank-only drift")):
        means = defaultdict(list)
        for (protocol, _, _, _), items in pair.items():
            means[protocol[:2]].append(st.mean(v[i] for v in items))
        protocols = {"S1", "S2", "S3"} if ds in CONTRASTS else {"S1", "S2"}
        require(set(means) == protocols, f"{ds}: unexpected protocol coverage")
        for baseline, expected in CONTRASTS.get(ds, {}).items():
            diff = st.mean(means["S3"]) - st.mean(means[baseline])
            require(abs(diff - expected[i]) < 1e-6, f"{ds}: {metric}, S3 minus {baseline}")
    published = {int(float(r["percentile"])): r for r in
                 rows(E / "monitor/monitor_percentile_summary.csv") if r["dataset_id"] == ds}
    require(set(published) == {60, 70, 80, 90, 95}, "monitor percentile grid")
    all_counts = {p: [0] * 4 for p in published}
    for model in {r["model_name"] for r in shap}:
        thresholds = st.quantiles([float(r["edi"]) for r in primary if r["model_name"] == model],
                                  n=100, method="inclusive")
        for r in shap:
            if r["model_name"] != model:
                continue
            baseline = r["protocol_id"].startswith("S1")
            if baseline and r["config_id_t1"].endswith("primary"):
                continue
            k = 0 if baseline else 2
            for percentile, counts in all_counts.items():
                counts[k] += int(float(r["edi"]) > thresholds[percentile - 1])
                counts[k+1] += 1
    fields = ("baseline_validation_exceedances", "baseline_validation_pairs",
              "temporal_shift_exceedances", "temporal_shift_pairs")
    for percentile, counts in all_counts.items():
        require(counts == [int(published[percentile][f]) for f in fields], f"{ds}: monitor {percentile}")
    require(tuple(all_counts[80]) == FLAGS_80[ds], f"{ds}: flag counts at the 80th percentile")
    held_flags, held_total, later_flags, later_total = all_counts[80]
    print(f"{ds}: {fits} runs, {nshap} SHAP and {npi} PI comparisons. "
          f"W1 scale: {scale:.6f}. Flags at the 80th percentile: "
          f"{held_flags}/{held_total} held-out S1, {later_flags}/{later_total} temporal.")


def matched_psi():
    def read(name):
        with gzip.open(E / "matched_psi" / name, "rt", encoding="utf-8") as f:
            return json.load(f)
    grid, saved = read("strata.json.gz"), read("summary.json.gz")
    totals = defaultdict(lambda: defaultdict(dict))
    for run in grid["runs"]:
        for values in run["rows"]:
            r = dict(zip(grid["fields"], values))
            key = (run["dataset"], r["panel"], r["category"], r["support"], r["condition"])
            group = totals[key][run["config"], run["model"]]
            require(run["seed"] not in group, "duplicate PSI stratum")
            group[run["seed"]] = r["rho"]
    require(len(grid["runs"]) == 96 and len(totals) == len(saved["rho"]) == 2916, "PSI grid size")
    for r in saved["rho"]:
        key = (r["dataset"], r["panel"], r["category"], r["support"], grid["keys"].index(r["key"]))
        groups = totals[key]
        require(all(set(v) == {42, 456, 2026} for v in groups.values()), "PSI seed coverage")
        medians = [st.median(v.values()) for v in groups.values() if None not in v.values()]
        require(len(medians) == r["complete"] and len(groups) == r["expected"], "PSI coverage")
        actual = st.median(medians) if medians else None
        require(actual == r["median"], "PSI median mismatch")
    print("Matched-flow PSI: 96 runs; all 2,916 correlation summaries agree.")


def auxiliary_diagnostics():
    base = E / "core/mlp_ig_tls_ig256_ediq95/results/tables"
    fits = rows(base / "predictive_metrics.csv")
    require(len(fits) == 24 and all(int(r["epochs_trained"]) == 25 for r in fits)
            and sorted(int(r["best_epoch"]) for r in fits) == [23] + [25]*23,
            "Neural training length and selected epoch")
    roles = rows(base / "ig_role_diagnostics.csv")
    expected = {(r["run_id"], r["protocol_id"], role) for r in fits
                for role in (("test", "train") if r["protocol_id"].startswith("S2") else ("test",))}
    actual = {(r["run_id"], r["protocol_id"], r["role"]) for r in roles}
    require(expected == actual and len(actual) == len(roles) == 33, "IG endpoint coverage")
    require(all(int(r["steps"]) == 256 and int(r["repeatability_n_samples"]) == 10
                and r["sample_ids_and_targets_match"] == "True" for r in roles), "IG endpoint design")
    require(sum(int(r["n_sampled"]) for r in roles) == 32991, "IG attribution count")
    for field, published, tolerance in (
        ("mean_completeness_error", .00428, .000005), ("max_completeness_error", .0971, .00005),
        ("repeatability_max_abs_difference", 6.20e-6, .005e-6),
    ):
        values = [float(r[field]) for r in roles]
        require(all(math.isfinite(v) and v >= 0 for v in values)
                and abs(max(values) - published) <= tolerance, f"IG: {field}")
    print("Integrated Gradients: 24 test and 9 training endpoints; 32,991 attributions and 330 repeated samples.")

    metrics = ("mean_feature_importance_variance", "mean_cosine_to_ensemble",
               "mean_topk_jaccard_to_ensemble")
    groups = defaultdict(list)
    tree_counts = defaultdict(list)
    for ds in COUNTS:
        tables = E / "core" / (ds + "_ediq95") / "results/tables"
        fits = rows(tables / "predictive_metrics.csv")
        data = rows(tables / "ensemble_diagnostics.csv")
        fit_keys = {(r["run_id"], r["model_name"], r["protocol_id"])
                    for r in fits if r["model_name"] != "logistic_regression"}
        keys = {(r["run_id"], r["model_name"], r["protocol_id"]) for r in data}
        require(keys == fit_keys and len(keys) == len(data), f"{ds}: tree diagnostic coverage")
        for r in data:
            name = r["model_name"]
            require(r["dataset_id"] == ds and float(r["n_trees_total"]) ==
                    {"random_forest": 200, "lightgbm": 25000, "xgboost": 15000}[name], "tree count")
            tree_counts[name].append(float(r["n_trees_with_splits"]))
            groups[ds, r["protocol_id"], name].append(r)
    require({k: (min(v), max(v)) for k, v in tree_counts.items()} ==
            {"random_forest": (200, 200), "lightgbm": (25000, 25000), "xgboost": (14986, 15000)},
            "trees with positive total importance")
    for rf, bounds in (
        (True, ((2.9e-5, 6.5e-5, .05e-5), (.965, .981, .0005), (.631, .725, .0005))),
        (False, ((1.05e-3, 2.67e-3, .005e-3), (.555, .716, .0005), (.278, .437, .0005))),
    ):
        for field, (low, high, rounding) in zip(metrics, bounds):
            means = [st.mean(float(r[field]) for r in group) for (_, _, name), group in groups.items()
                     if (name == "random_forest") == rf]
            require(abs(min(means) - low) <= rounding and abs(max(means) - high) <= rounding,
                    f"tree diagnostic range: {field}")
    print("Tree diagnostics: all 189 tree-based runs and the reported ranges by protocol agree.")


def main():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        expected, rel = line.split("  ", 1)
        require(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected,
                f"checksum mismatch: {rel}")
    print(f"Verified checksums for {len(manifest)} files.")
    for ds in COUNTS:
        core(ds)
    panel = rows(E / "coverage/class_pair_population_coverage.csv")
    missing = [r for r in panel if r["measurement_status"] == "missing"]
    require(len(panel) == 12600 and len(missing) == 765, "coverage")
    require(all(min(int(r["n_class_t1"]), int(r["n_class_t2"])) == 0 and
                min(int(r["sampled_n_t1"]), int(r["sampled_n_t2"])) > 0 for r in missing),
            "missing class comparisons")
    matched_psi()
    auxiliary_diagnostics()
    print("PASS: run counts, drift scores, protocol differences, coverage and flag rates agree.")


if __name__ == "__main__":
    main()
