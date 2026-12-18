"""Reconstruct the calendar, support, training-overlap and ranking sensitivity results."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
DATA = E / "sensitivity"
PAIR = ["protocol", "model_name", "run_id_t1", "run_id_t2"]
SETS = ("tls_year22", "quicext25", "quic22")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def rank_correlations(x, y, n_train, n_test):
    """Correlate ranks before and after linear projection on both ranked counts."""
    a = np.column_stack([rankdata(v, method="average") for v in (x, y, n_train, n_test)])
    require(np.isfinite(a).all(), "Undefined inputs to the support adjustment")
    design = np.column_stack([np.ones(len(a)), a[:, 2:]])
    fitted = design @ np.linalg.lstsq(design, a[:, :2], rcond=None)[0]
    residuals = a[:, :2] - fitted
    require((residuals.std(axis=0) > 1e-10).all(), "Undefined partial correlation")
    return np.corrcoef(a[:, :2].T)[0, 1], np.corrcoef(residuals.T)[0, 1]


def support(ds, frame):
    extra = pd.read_csv(DATA / f"{ds}.csv")
    frozen = frame[frame.protocol.eq("S2")].copy()
    frozen["run"] = frozen.run_id_t1.str.replace(r"::train$", "", regex=True)
    frozen["label"] = frozen.class_id.astype(int)
    joined = frozen.merge(extra, on=["run", "label"], validate="one_to_one")
    require(len(extra) == len(joined) == len(frozen) and joined.dataset.eq(ds).all(), ds)
    require(np.allclose(joined.edi, joined.original, atol=1e-9, rtol=0)
            and joined.n_class_t1.eq(joined.n_original).all()
            and joined.n_class_t2.eq(joined.n_target).all(), "Frozen rows differ")
    ok = joined.n_retained.gt(0)
    require(joined.n_retained.between(0, joined.n_original).all() and
            joined.excluded_edi.notna().eq(ok).all() and
            joined.excluded_edi[ok].between(0, 1).all(), "Bad inclusion counts")
    means = joined[ok].groupby("run")[["edi", "excluded_edi", "tko_at_10", "excluded_tko"]].mean()
    require(len(means) == joined.run.nunique(), "At least one run lost every application")
    outcome = dict(dataset=ds, evaluable=len(joined), retained=int(ok.sum()),
                   correct_training_draws=int(joined.n_original.sum()),
                   removed=int((joined.n_original - joined.n_retained).sum()), **means.mean())
    coefs = []
    for (model, config, seed), g in joined.groupby(["model_name", "config_id_t1", "seed_t1"]):
        entry = dict(dataset=ds, model=model, config=config, seed=seed)
        for key in ["size", "timing"]:
            entry[key], entry[key + "_adjusted"] = rank_correlations(
                g[key], g.edi, g.n_original, g.n_target)
        coefs.append(entry)
    runs = pd.DataFrame(coefs)
    by_group = runs.groupby(["model", "config"])
    require(by_group.size().eq(3).all(), "Incomplete seed group")
    summary = by_group[["size", "size_adjusted", "timing", "timing_adjusted"]].median().median()
    return {**outcome, **summary}, coefs


def flags(score, calibration, models):
    cut = score[calibration].groupby(models[calibration]).quantile(.80)
    thresholds = models.map(cut)
    require(thresholds.notna().all(), "Incomplete calibration")
    return score > thresholds


def calibration(ds, f):
    rank = (1 - f.tko_at_10 + (1 - f.spearman_rho)/2)/2
    require(np.allclose(rank, f.edi_pi), "Rank-only calculation")
    primary = f.config_id_t1.str.endswith("primary")
    for cfg in sorted(f.loc[f.protocol.eq("S1"), "config_id_t1"].unique()):
        cal = f.config_id_t1.eq(cfg)
        ref = f.loc[cal, "w1_shift"].quantile(.95)
        index = (2*rank + 1 - f.sign_stability + (f.w1_shift/ref).clip(upper=1))/4
        if cfg.endswith("primary"):
            require(np.allclose(index, f.edi, atol=1e-9, rtol=0), "Original scale mismatch")
        scores = index.groupby([f[k] for k in PAIR]).mean().groupby(level=0).mean()
        flag = flags(index, cal, f.model_name)
        rank_flag = flags(rank, cal, f.model_name)
        scale_only = flags(index, primary, f.model_name)
        period_only = flags(f.edi, cal, f.model_name)
        for protocol, g in f[~cal].groupby("protocol"):
            i = g.index
            e, r = flag.loc[i], rank_flag.loc[i]
            record = dict(dataset=ds, reference=cfg, scale=ref, protocol=protocol,
                          mean_edi_all_pairs=scores[protocol], n=len(i), flags=int(e.sum()),
                          rate=e.mean(), both=int((e & r).sum()), edi_only=int((e & ~r).sum()),
                          rank_only=int((r & ~e).sum()), neither=int((~e & ~r).sum()))
            if "S3" in scores and protocol == "S3":
                record.update(s3_minus_s2=scores["S3"] - scores["S2"],
                              s3_minus_s1=scores["S3"] - scores["S1"])
            if protocol != "S1":
                record.update(scale_only=scale_only.loc[i].mean(), period_only=period_only.loc[i].mean())
            yield record


def omissions(ds, f):
    if "S3" not in set(f.protocol):
        return
    for unit in ("model_name", "seed", "S3 window"):
        if unit == "model_name":
            omitted = {m: f.model_name == m for m in f.model_name.unique()}
        elif unit == "seed":
            omitted = {s: (f.seed_t1 == s) | (f.seed_t2 == s) for s in f.seed_t1.unique()}
        else:
            windows = set(f.loc[f.protocol == "S3", ["config_id_t1", "config_id_t2"]].values.flat)
            omitted = {w: (f.config_id_t1 == w) | (f.config_id_t2 == w) for w in sorted(windows)}
        for key, drop in omitted.items():
            means = f[~drop].groupby(PAIR)[["edi", "tko_at_10"]].mean().groupby(level=0).mean()
            for base in ("S1", "S2"):
                change = means.loc["S3"] - means.loc[base]
                yield dict(dataset=ds, unit=unit, omitted=str(key), reference=base,
                           edi=change.edi, shared=10*change.tko_at_10)


def turnover(f, figures, tables):
    data = pd.read_csv(DATA / "example.csv")
    cols = pd.MultiIndex.from_product([["w03", "w05"], [42, 456, 2026]])
    weights = data.pivot(index="feature", columns=["window", "seed"], values="mean_abs")[cols]
    require(weights.shape == (53, 6) and np.isfinite(weights).all().all(), "Example incomplete")
    ranks = weights.rank(ascending=False, method="min").astype(int)
    example = f[(f.protocol == "S3") & (f.model_name == "random_forest") & (f.class_id == 0)
                & f.config_id_t1.str.endswith("w03") & f.config_id_t2.str.endswith("w05")]
    rf = f[f.model_name.eq("random_forest")]
    ref = rf.loc[rf.config_id_t1.eq("S1-TLS-primary"), "edi"]
    within = rf.loc[rf.protocol.eq("S1") & rf.class_id.eq(0), "tko_at_10"]
    fits = pd.read_csv(E / "core/tls_year22_ediq95/results/tables/predictive_metrics.csv")
    scores = fits.set_index("run_id", verify_integrity=True).macro_f1
    detail = example[["seed_t1", "edi", "tko_at_10", "spearman_rho"]].copy()
    detail["s1_shared_mean"] = 10 * within.mean()
    for side in ("t1", "t2"):
        detail[f"macro_f1_{side}"] = example[f"run_id_{side}"].map(scores)
    for pct in (70, 80):
        cutoff = ref.quantile(pct / 100)
        detail[f"threshold_{pct}"] = cutoff
        detail[f"flag_{pct}"] = detail.edi > cutoff
    require(len(detail) == 3 and not detail.isna().any().any(), "Incomplete example")
    detail.sort_values("seed_t1").to_csv(tables / "application_comparisons.csv", index=False)
    for seed in (42, 456, 2026):
        row, = example[example.seed_t1.eq(seed)].itertuples()
        a, b = ranks["w03", seed], ranks["w05", seed]
        require((a <= 10).sum() == (b <= 10).sum() == 10 and
                ((a <= 10) & (b <= 10)).sum() == 10 * row.tko_at_10, "Feature overlap")
        for window, expected in (("w03", row.n_class_t1), ("w05", row.n_class_t2)):
            samples = data[(data.window == window) & (data.seed == seed)]
            require(samples.n.eq(expected).all(), "Application sample size")
    ranks = ranks.loc[ranks.min(axis=1) <= 10]
    ranks = ranks.loc[ranks.w03.mean(axis=1).sort_values(kind="stable").index]
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 7.4}):
        fig, ax = plt.subplots(figsize=(3.4, 0.53 + 0.16*len(ranks)))
        fig.subplots_adjust(left=.328, right=.99, top=.81, bottom=.015)
        ax.set(xlim=(0, 6), ylim=(len(ranks), 0))
        ax.set_axis_off()
        for i, (label, values) in enumerate(ranks.iterrows()):
            ax.text(-.09, i+.5, label, va="center", ha="right", fontsize=7)
            for j, v in enumerate(values):
                color = "#d3e8f5" if v <= 10 else "#f5f5f5"
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white"))
                ax.text(j+.5, i+.5, str(v), ha="center", va="center",
                        weight="bold" if v <= 10 else "normal")
        ax.axvline(3, lw=.85, color="#303030")
        for j, (_, seed) in enumerate(ranks.columns):
            ax.text(j+.5, -.5, str(seed), va="center", ha="center")
        for j, month in enumerate(["October", "December"]):
            ax.text(1.5+j*3, -1.65, month, va="center", ha="center", weight="bold", fontsize=8)
        ax.text(-.09, -.5, "Seed", ha="right", va="center")
        fig.savefig(figures / "Figure_5.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    return ranks


def article_tables(tables, references):
    shap, pi = [], []
    coverage = pd.read_csv(E / "coverage/class_pair_population_coverage.csv")
    for ds, name in zip(SETS, ("TLS-Year22", "QUICEXT-25", "QUIC22"), strict=True):
        raw = pd.read_csv(E / "core" / f"{ds}_ediq95/results/tables/stability_metrics.csv")
        counts, global_scores = [name], [name]
        for protocol in ("S1", "S2", "S3"):
            ledger = coverage[(coverage.dataset_id == ds) & coverage.protocol_id.str.startswith(protocol)]
            rows = raw[raw.protocol_id.str.startswith(protocol)]
            local = rows[rows.method == "shap"]
            perm = rows[rows.method == "permutation"]
            pairs = len(ledger.drop_duplicates(PAIR[1:]))
            require(len(ledger) == 50 * pairs and ledger.edi.notna().sum() == len(local),
                    "Expected and evaluable class comparisons")
            counts.append(f"{len(local):,}/{len(ledger):,} ({pairs})".replace(",", "{,}") if pairs else "--")
            global_scores.append(f"{perm.edi_pi.mean():.3f} ({len(perm)})" if len(perm) else "--")
        shap.append(" & ".join(counts) + r" \\")
        pi.append(" & ".join(global_scores) + r" \\")
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"\textbf{Dataset} & \textbf{S1} & \textbf{S2} & \textbf{S3} \\", r"\midrule",
             r"\multicolumn{4}{l}{\emph{SHAP: evaluable / possible application comparisons}}\\",
             *shap, r"\midrule", r"\multicolumn{4}{l}{\emph{Global PI: mean rank-only drift (0 to 1)}}\\",
             *pi, r"\bottomrule", r"\end{tabular}"]
    (tables / "core_coverage.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

    tls = {(r["reference"], r["protocol"]): r for r in references if r["dataset"] == "tls_year22"}
    lines = [r"\newcommand{\calibrationrows}{%"]
    for period, config in (("April", "robustness-a"), ("June", "primary"), ("September", "robustness-b")):
        reference = "S1-TLS-" + config
        rates = [f"{100*tls[reference, p]['rate']:.1f}" for p in ("S1", "S2", "S3")]
        diff = tls[reference, "S3"]["s3_minus_s2"]
        lines.append(" & ".join([period, *rates, f"{diff:.5f}"]) + r" \\")
    (tables / "calibration.tex").write_text("\n".join(lines) + "\n}\n", encoding="ascii")


def training_designs():
    catalog = yaml.safe_load((ROOT / "configs/experiments/temporal_splits.yaml").read_text())
    for ds, key in zip(SETS, ("tls", "quicext", "quic"), strict=True):
        fits = pd.read_csv(E / "core" / f"{ds}_ediq95/results/tables/predictive_metrics.csv")
        frozen = fits[fits.protocol_id == "S2_forward_time"]
        study = catalog["S2_forward_time"][key]["configurations"]
        periods = {c["config_id"]: (tuple(c["train_periods"]), c["val_period"]) for c in study}
        groups = {(periods[r.config_id], r.model_name, r.seed) for r in frozen.itertuples()}
        yield dict(dataset=ds, runs=len(fits), frozen_runs=len(frozen), frozen_designs=len(groups),
                   designs=len(fits) - len(frozen) + len(groups))


def build(out):
    tables, figures = out / "tables", out / "figures"
    for d in (tables, figures):
        d.mkdir(exist_ok=True, parents=True)
    designs = pd.DataFrame(training_designs())
    require(designs.iloc[:, 1:].sum().tolist() == [252, 96, 48, 204], "Training design counts")
    designs.to_csv(tables / "training_designs.csv", index=False)
    totals, strata, references, deleted = [], [], [], []
    for ds in SETS:
        raw = pd.read_csv(E / "core" / f"{ds}_ediq95/results/tables/stability_metrics.csv")
        f = raw[raw.method == "shap"].copy()
        f["protocol"] = f.protocol_id.str[:2]
        summary, rows = support(ds, f)
        totals.append(summary)
        strata.extend(rows)
        references.extend(calibration(ds, f))
        deleted.extend(omissions(ds, f))
        if ds == "tls_year22":
            turnover(f, figures, tables).to_csv(tables / "application_ranks.csv")
    require(len(strata) == 96 and len(deleted) == 40, "Missing frozen runs or omissions")
    for filename, records in [("sensitivity", totals), ("support_adjustment", strata),
                               ("calibration", references), ("omitted_designs", deleted)]:
        pd.DataFrame(records).to_csv(tables / (filename + ".csv"), index=False)
    article_tables(tables, references)
    checks = pd.DataFrame(json.loads((DATA / "pilot_residuals.json").read_text()))
    require(len(checks) == 36 and not checks.duplicated(["model", "cycles", "seed"]).any(),
            "Incomplete common-output checks")
    errors = checks[["maximum_additivity_error", "maximum_class_sum_error"]]
    require(((errors >= 0) & (errors < 1e-5)).all().all(), "Common-output residual")
    checks.groupby("model")[list(errors.columns)].max().to_csv(tables / "pilot_errors.csv")


if __name__ == "__main__":
    build(ROOT / "build")
