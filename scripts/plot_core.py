"""Generate pair-weighted protocol tables and figures from the published evidence."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
OUT = ROOT / "build"
DS = {"tls_year22": "TLS-Year22", "quicext25": "QUICEXT-25", "quic22": "QUIC22"}
PAIR = ["protocol_id", "model_name", "run_id_t1", "run_id_t2"]
COLORS = ["#336497", "#C2622C", "#177664"]
PCTS = [60, 70, 80, 90, 95]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
    }
)


PERIODS = {
    "tls_year22": [
        ("S2-TLS-short", "Jun./Aug.", "2 m"),
        ("S2-TLS-medium", "Apr./Jul.", "3 m"),
        ("S2-TLS-long", "Apr./Oct.", "6 m"),
    ],
    "quicext25": [
        ("S2-QE-short", "Sep./Nov.", "2 m"),
        ("S2-QE-medium", "Sep./Jan.", "4 m"),
        ("S2-QE-long", "Sep./Apr.", "7 m"),
    ],
    "quic22": [("S2-QUIC-1wk", "W44/W46", "2 w"), ("S2-QUIC-2wk", "W44/W47", "3 w")],
}


def with_scores(frame):
    frame = frame.copy()
    if frame.duplicated(PAIR + ["class_id"]).any():
        raise ValueError("Duplicate application within comparison pair")
    frame["rank_drift"] = 0.75 - 0.5 * frame.tko_at_10 - 0.25 * frame.spearman_rho
    frame["retained"] = 10 * frame.tko_at_10
    frame["support"] = frame[["n_class_t1", "n_class_t2"]].min(axis=1)
    primary = frame.config_id_t1.str.endswith("-primary")
    ref = frame[primary].groupby("model_name").w1_shift.quantile(0.95)
    scale = frame.model_name.map(ref)
    if not (scale > 0).all():
        raise ValueError("No positive primary W1 scale for one or more models")
    frame["model_scaled"] = (
        2 * frame.rank_drift
        + 1
        - frame.sign_stability
        + (frame.w1_shift / scale).clip(upper=1)
    ) / 4
    return frame


SCORES = ["edi", "rank_drift", "retained", "model_scaled"]


def common_panel(frame, minimum):
    """Within each model, require enough correct flows across all selected pairs."""
    expected = frame.drop_duplicates(PAIR).groupby("model_name").size()
    support = frame.groupby(["model_name", "class_id"]).support
    keep = (support.transform("size") == frame.model_name.map(expected)) & (
        support.transform("min") >= minimum
    )
    panel = frame.loc[keep]
    if panel.drop_duplicates(PAIR).shape[0] != expected.sum():
        raise ValueError("No eligible applications for at least one evaluation pair")
    return panel


def temporal_budgets():
    budgets = pd.read_csv(E / "monitor/results/tables/monitor_budget_summary.csv")
    budgets = budgets[
        (budgets.percentile == 80)
        & (budgets.threshold_policy == "recalibrated_at_budget")
        & (budgets.evaluation_scope == "temporal_shift")
    ]
    counts = pd.read_csv(
        E / "monitor/results/tables/monitor_budget_effective_support.csv"
    )
    counts = counts[~counts.protocol_id.str.startswith("S1")]
    rows = []
    for ds in DS:
        group = budgets[budgets.dataset_id == ds].sort_values("budget_per_class")
        full = group.iloc[-1]
        if not np.isclose(full.decision_agreement_mean, 1):
            raise ValueError("Full-budget reference disagrees with itself")
        for t in group.iloc[:-1].itertuples():
            support = counts[
                (counts.dataset_id == ds)
                & (counts.budget_per_class == t.budget_per_class)
            ]
            n = support.groupby("subsample_seed").n_class_window_pairs.sum()
            if (
                len(n) != t.n_subsample_seeds
                or not (n == full.n_pairs_per_seed_min).all()
                or not (
                    t.n_pairs_per_seed_max
                    == t.n_pairs_per_seed_min
                    == full.n_pairs_per_seed_min
                )
            ):
                raise ValueError("Unequal comparison counts across sampling seeds")
            # Equal-sized decisions per seed and a shared full-budget reference
            # allow the pooled kappa to be computed from the marginal rates.
            p, q = full.exceedance_rate_mean, t.exceedance_rate_mean
            expected = p * q + (1 - p) * (1 - q)
            rows.append(
                dict(
                    dataset=ds,
                    cap=t.budget_per_class,
                    agreement=t.decision_agreement_mean,
                    kappa=(t.decision_agreement_mean - expected) / (1 - expected),
                    attainment=support.fully_supported_pairs.sum() / n.sum(),
                )
            )
    return pd.DataFrame(rows)


def comparison_tables(ds, frame, fits):
    groups = []
    period_f1 = fits.groupby("config_id").macro_f1.mean()
    for protocol, other in [("S2", None), ("S3", None), ("S3", "S1"), ("S3", "S2")]:
        if protocol == "S3" and ds == "quic22":
            continue
        codes = [protocol] if other is None else [protocol, other]
        selected = frame[frame.protocol_id.str[:2].isin(codes)]
        for floor in [None, 1, 20]:
            data = selected if floor is None else common_panel(selected, floor)
            keys = PAIR + ["config_id_t1", "config_id_t2", "seed_t1", "seed_t2"]
            pairs = data.groupby(keys)[SCORES].mean().reset_index()
            pairs["protocol"] = pairs.protocol_id.str[:2]
            if other is None:
                stats = (
                    pairs.groupby(["config_id_t1", "config_id_t2"])[SCORES]
                    .mean()
                    .reset_index()
                )
                stats["f1_t1"] = (
                    stats.config_id_t1.map(period_f1) if protocol == "S3" else np.nan
                )
                stats["f1_t2"] = stats.config_id_t2.map(period_f1)
                groups.append(
                    stats.assign(dataset=ds, comparison=protocol, floor=floor or 0)
                )
            else:
                for axis in (
                    ["all", "model_name", "seed_t1"]
                    if other == "S2"
                    else ["all", "model_name"]
                ):
                    pairs["all"] = "overall"
                    stats = pairs.groupby(["protocol", axis])[SCORES].mean()
                    diff = (
                        (stats.loc["S3"] - stats.loc[other])
                        .rename_axis("group")
                        .reset_index()
                    )
                    groups.append(
                        diff.assign(
                            dataset=ds,
                            comparison="S3-" + other,
                            floor=floor or 0,
                            grouping=axis,
                        )
                    )
    return pd.concat(groups, ignore_index=True)


def period_rows(panel):
    data = panel[(panel.comparison == "S2") & (panel.floor == 0)].set_index(
        "config_id_t1"
    )
    lines = []
    for ds, items in PERIODS.items():
        for j, (config, period, gap) in enumerate(items):
            row = data.loc[config]
            lines.append(
                f"{DS[ds] if not j else ''} & {period} & {gap} & {row.f1_t2:.3f} & {row.edi:.3f}"
                + r" \\"
            )
    return lines


def support_rows():
    """Compare fixed sets of applications before and after equalizing flow counts."""
    contrasts = pd.read_csv(E / "sampling/contrasts.csv")
    fixed = contrasts.query("model == 'ALL' and panel == 'fixed'").set_index(
        ["dataset", "floor"], verify_integrity=True
    )
    resampled = pd.read_csv(E / "sampling/resampling_summary.csv")
    medians = resampled.query("model == 'ALL' and comparison == 'contrast'").set_index(
        ["dataset", "budget", "score"], verify_integrity=True
    )
    lines = []
    for minimum, used in [(1, None), (10, None), (20, None), (10, 5), (10, 10)]:
        cells = [str(minimum), "All" if used is None else str(used)]
        for ds in ("tls_year22", "quicext25"):
            entry = fixed.loc[(ds, minimum), :]
            # Each eligible model-application combination contributes nine pairs per protocol.
            n, remainder = divmod(int(entry.S2_rows), 9)
            require(not remainder and entry.S2_rows == entry.S3_rows
                    and entry.S2_pairs == entry.S3_pairs == 36, "Incomplete fixed cohort")
            cells.append(str(n))
            for score in ("edi", "rank_only"):
                value = entry[score]
                if used is not None:
                    row = medians.loc[(ds, str(used), score), :]
                    require(row.draws == 100 and np.isclose(row.full_cohort, value),
                            "Resampling reference differs from fixed cohort")
                    value = row["median"]
                cells.append(f"{value:.4f}")
        if used == 5:
            lines.append(r"\midrule")
        lines.append(" & ".join(cells) + r" \\")
    return lines


def budget_rows(budgets):
    lines = []
    for ds, group in budgets.groupby("dataset", sort=False):
        for j, v in enumerate(group.itertuples()):
            lines.append(
                f"{DS[ds] if not j else ''} & {v.cap} & {v.agreement:.1%} & {v.kappa:.3f} & {v.attainment:.1%}".replace(
                    "%", r"\%"
                )
                + r" \\"
            )
    return lines


def save(fig, number, out):
    fig.savefig(
        out / "figures" / f"Figure_{number}.pdf",
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return fig


def protocol_means(frame):
    # Each model and endpoint pair has equal weight, irrespective of class coverage.
    pairs = frame.groupby(PAIR)[SCORES].mean()
    return pairs.groupby(level=0).mean().rename(index=lambda x: x[:2])


def save_period_details(ds, frame, destination):
    """Keep each class and fitted pair identifiable in the period comparisons."""
    labels = json.loads((E / "datasets" / (ds + "_export_manifest.json")).read_text())[
        "encoded_label_mapping"
    ]
    columns = [
        "config_id_t1",
        "config_id_t2",
        "model_name",
        "seed_t1",
        "seed_t2",
        "class_id",
        "n_class_t1",
        "n_class_t2",
        "edi",
        "rank_drift",
        "retained",
    ]
    details = frame[columns].copy()
    details["application"] = details.class_id.astype(str).map(labels)
    if details.application.isna().any():
        raise ValueError(f"Missing application name: {ds}")
    details.to_csv(destination / f"{ds}_application_pairs.csv", index=False)
    if ds == "quic22":
        return
    short, medium, long = [item[0] for item in PERIODS[ds]]
    frozen = details[details.config_id_t1.isin([short, medium, long])]
    wide = frozen.pivot(
        index=["model_name", "seed_t1", "class_id"],
        columns="config_id_t1",
        values="edi",
    )
    matched = wide[[medium, long]].dropna().copy()
    matched["long_minus_medium"] = matched[long] - matched[medium]
    matched.to_csv(destination / f"{ds}_matched_frozen.csv")
    by_fit = (
        details[details.config_id_t1.str.startswith(("S2", "S3"))]
        .groupby(["model_name", "seed_t1", "config_id_t1", "config_id_t2"])[
            ["edi", "rank_drift", "retained"]
        ]
        .mean()
    )
    by_fit.to_csv(destination / f"{ds}_periods_by_fit.csv")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def collect(destination):
    summaries, sensitivity, flags, panels = {}, {}, {}, []
    expected = pd.read_csv(E / "monitor/monitor_percentile_summary.csv")
    for ds in DS:
        folder = E / "core" / f"{ds}_ediq95/results/tables"
        fits = pd.read_csv(folder / "predictive_metrics.csv")
        frame = (
            pd.read_csv(folder / "stability_metrics.csv")
            .query("method == 'shap'")
            .copy()
        )
        frame = with_scores(frame)
        panels.append(comparison_tables(ds, frame, fits))
        save_period_details(ds, frame, destination)
        means = protocol_means(frame)
        f1 = fits.groupby(["protocol_id", "model_name"]).macro_f1.mean()
        means["f1"] = f1.groupby(level=0).mean().rename(index=lambda x: x[:2])
        summaries[ds] = means
        print(ds, means.round(6).to_string(), sep="\n")
        frozen = frame.loc[frame.protocol_id == "S2_forward_time"].copy()
        rho = (
            frozen.groupby(["model_name", "config_id_t1", "seed_t1"])[
                ["edi", "support"]
            ]
            .corr(method="spearman")
            .xs("edi", level=3)
            .support
        )
        require(
            len(rho) == (24 if ds == "quic22" else 36) and rho.notna().all(),
            f"Missing support correlations: {ds}",
        )
        print(
            "Support vs EDI:",
            len(rho),
            "runs;",
            rho.groupby(level=[0, 1]).median().median(),
        )
        if "S3" in means.index:
            norm = pd.read_csv(folder / "edi_normalization_sensitivity.csv")
            pairs = (
                norm.query("method == 'shap'")
                .groupby(["normalization_id"] + PAIR)
                .edi.mean()
            )
            grid = pairs.groupby(level=[0, 1]).mean().unstack()
            delta = grid["S3_rolling_window"] - grid["S2_forward_time"]
            require(
                np.isclose(delta.q95_clip, means.edi.S3 - means.edi.S2),
                f"Primary scale mismatch: {ds}",
            )
            delta["rank"] = means.rank_drift.S3 - means.rank_drift.S2
            delta["model_scale"] = means.model_scaled.S3 - means.model_scaled.S2
            sensitivity[ds] = delta
            print(delta.round(6).to_string())
        cal = frame.config_id_t1.str.endswith("primary")
        require(
            frame.loc[cal, "protocol_id"].str.startswith("S1").all(),
            f"Invalid calibration protocol: {ds}",
        )
        held = frame.loc[~cal].copy()
        held["protocol"] = held.protocol_id.str[:2]
        for pct in PCTS:
            limits = frame[cal].groupby("model_name").edi.quantile(pct / 100)
            threshold = held.model_name.map(limits)
            require(
                threshold.notna().all(),
                f"Undefined threshold: {ds} at percentile {pct}",
            )
            held["hit"] = held.edi > threshold
            rates = held.groupby("protocol").hit.agg(["sum", "size"])
            rates["missing"] = (
                50 * held.drop_duplicates(PAIR).groupby("protocol").size()
                - rates["size"]
            )
            rates["fraction"] = rates["sum"] / rates["size"]
            flags[ds, pct] = rates
            # Reconcile every protocol split with the original pooled reference.
            row = expected[
                (expected.dataset_id == ds) & (expected.percentile == pct)
            ].iloc[0]
            for subset, key in [
                (rates.loc[["S1"]], "baseline_validation"),
                (rates.drop("S1"), "temporal_shift"),
            ]:
                require(
                    subset["sum"].sum() == row[key + "_exceedances"],
                    f"Flag count mismatch: {ds} at percentile {pct}",
                )
                require(
                    subset["size"].sum() == row[key + "_pairs"],
                    f"Denominator mismatch: {ds} at percentile {pct}",
                )
        print(flags[ds, 80].to_string())
    return summaries, sensitivity, flags, pd.concat(panels, ignore_index=True)


def protocol_figure(means, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.48))
    fig.subplots_adjust(wspace=0.25, top=0.77, bottom=0.13, left=0.068, right=0.99)
    for ax, field, title, ymax in zip(
        axes, ["f1", "edi"], ["(a) Mean macro-F1", "(b) Mean SHAP EDI"], [1, 0.30]
    ):
        for j, label in enumerate(["S1", "S2", "S3"]):
            for i, ds in enumerate(DS):
                if label not in means[ds].index:
                    continue
                x = i + (j - (len(means[ds]) - 1) / 2) * 0.25
                val = means[ds].loc[label, field]
                ax.bar(
                    x,
                    val,
                    width=0.228,
                    color=COLORS[j],
                    edgecolor="white",
                    lw=0.3,
                    hatch=["", "///", ".."][j],
                    label=(
                        ["S1: Within period", "S2: Frozen", "S3: Retrained"][j]
                        if i == 0
                        else None
                    ),
                )
                ax.text(
                    x,
                    val + 0.026 * ymax,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    rotation=90,
                )
        ax.set_xticks(range(3), list(DS.values()))
        ax.set_xlim(-0.52, 2.46)
        ax.set_ylim(0, ymax)
        ax.set_title(title)
        ax.grid(axis="y", lw=0.45, color=".86")
        ax.tick_params(axis="x", length=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False
    )
    return save(fig, 4, out)


def contrasts(deltas, out):
    labels = {
        "q90_clip": "90th percentile",
        "q95_clip": "95th (primary)",
        "q99_clip": "99th percentile",
        "calibration_minmax": "Min-max",
        "calibration_ecdf": "ECDF",
        "without_w1": "Without $W_1$",
        "model_scale": "95th per model",
        "rank": "Ranks only",
    }
    fig, ax = plt.subplots(figsize=(3.53, 2.43))
    y = np.arange(len(labels))
    ax.axhspan(0.54, 1.46, color="#edf1f6", zorder=-1)
    for ds, marker, color, off in zip(deltas, ["o", "s"], COLORS, [-0.12, 0.12]):
        ax.scatter(
            deltas[ds].loc[list(labels)],
            y + off,
            color=color,
            s=18,
            marker=marker,
            label=DS[ds],
            zorder=3,
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, labels.values())
    ax.set_ylim(7.55, -0.55)
    ax.set_xlim(-0.002, 0.124)
    ax.set_xticks(np.arange(0, 0.121, 0.02))
    ax.set_xlabel("Mean drift difference (S3 minus S2)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=".85", lw=0.45)
    ax.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=2,
        handletextpad=0.15,
        columnspacing=0.6,
        borderaxespad=0,
    )
    return save(fig, 6, out)


def monitor(flags, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.28), sharey=True)
    fig.subplots_adjust(left=0.076, right=0.981, top=0.76, bottom=0.225, wspace=0.15)
    for ds, ax in zip(DS, axes):
        for i, (p, name) in enumerate(
            [("S1", "Held-out S1"), ("S2", "S2: Frozen"), ("S3", "S3: Retrained")]
        ):
            if p in flags[ds, 80].index:
                values = [100 * flags[ds, q].loc[p, "fraction"] for q in PCTS]
                ax.plot(
                    PCTS,
                    values,
                    ["o-", "s--", "^-."][i],
                    color=COLORS[i],
                    ms=4,
                    lw=1.3,
                    label=name,
                )
        ax.set_title(DS[ds])
        ax.set_xticks(PCTS)
        ax.set_ylim(0, 100)
        ax.grid(color=".88", lw=0.45)
    axes[0].set_ylabel("Comparisons flagged (%)")
    axes[1].set_xlabel("S1 calibration percentile")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False
    )
    return save(fig, 8, out)


def associations(out):
    with gzip.open(E / "matched_psi/strata.json.gz", "rt") as stream:
        grid = json.load(stream)
    rows = []
    for run in grid["runs"]:
        for values in run["rows"]:
            v = dict(zip(grid["fields"], values))
            rep, rule, bins, policy, cohort = grid["keys"][v["condition"]]
            if (rep, rule, bins) != ("transformed", "legacy", 10):
                continue
            if v["panel"] == "primary":
                require(
                    (policy, cohort) == ("reestimated", "correct"),
                    "Unexpected PSI cohort",
                )
                condition = str(v["support"])
            elif policy == "fixed_broad" and v["support"] == 1:
                condition = cohort
            else:
                continue
            rows.append(
                [
                    run["dataset"],
                    v["category"],
                    run["config"],
                    run["model"],
                    run["seed"],
                    condition,
                    v["rho"],
                    v["n"],
                ]
            )
    keys = ["dataset", "category", "config", "model", "seed"]
    frame = pd.DataFrame(rows, columns=keys + ["condition", "rho", "n"])
    values = frame.pivot(index=keys, columns="condition", values="rho")
    counts = frame.groupby(keys[:2] + ["condition"]).n.sum().unstack()
    require(
        (counts["correct"] == counts["broad"]).all()
        and (counts["correct"] == counts["draw_broad"]).all(),
        "Fixed-bin PSI panel counts differ",
    )
    print("Eligible comparisons", counts[["1", "broad"]].to_string(), sep="\n")
    # Pair comparisons before taking medians; incomplete seed groups are undefined.
    values["matched-broad"] = values.draw_broad - values.broad
    values["selected-draw"] = values.correct - values.draw_attribution
    groups = values.groupby(level=keys[:-1])
    summary = (
        groups.median().where(groups.count() == 3).groupby(level=keys[:2]).median()
    )
    print(summary.round(5).to_string())
    cats = ["packet_size_volume", "timing_interarrival", "transport_state"]
    index = [(ds, cat) for ds in DS for cat in cats]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.03, 3.22), gridspec_kw={"width_ratios": [4, 3]}
    )
    fig.subplots_adjust(left=0.315, right=0.99, top=0.83, bottom=0.17, wspace=0.12)
    cmap = LinearSegmentedColormap.from_list("rank", ["#ab4920", "#fffdf7", "#134c75"])
    cmap.set_bad("#e9edf1")
    for j, (ax, cols, heading) in enumerate(
        zip(
            axes,
            [["1", "10", "20", "50"], ["broad", "draw_broad", "correct"]],
            ["(a) Minimum correct flows", "(b) Fixed training bins"],
        )
    ):
        matrix = summary.reindex(index)[cols].to_numpy()
        img = ax.imshow(matrix, aspect="auto", vmin=-1, vmax=1, cmap=cmap)
        ax.set_title(heading, pad=20)
        ax.set_xticks(
            range(len(cols)), cols if j == 0 else ["Broad", "Matched", "Correct"]
        )
        ax.xaxis.tick_top()
        ax.set_yticks(
            range(9),
            ["Size/volume", "Timing", "Transport state"] * 3 if j == 0 else [""] * 9,
        )
        ax.tick_params(axis="both", length=0)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for line in [2.5, 5.5]:
            ax.axhline(line, color="white", lw=3)
        for (row, col), v in np.ndenumerate(matrix):
            value = (
                f"{v:.2f}" if np.isfinite(v) else ("N" if j == 0 and col == 3 else "C")
            )
            ax.text(
                col,
                row,
                value,
                va="center",
                ha="center",
                color="white" if abs(v) >= 0.58 else "#111111",
                fontsize=8,
            )
    for i, ds in enumerate(DS):
        fig.text(
            0.003,
            0.83 - (i + 0.5) * 0.66 / 3,
            DS[ds],
            fontweight="bold",
            va="center",
            fontsize=8,
        )
    cax = fig.add_axes([0.33, 0.077, 0.47, 0.026])
    fig.colorbar(img, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cax.tick_params(length=2, pad=1, labelsize=7)
    fig.text(0.31, 0.089, r"Spearman $\rho$", va="center", ha="right")
    summary.to_csv(out / "tables/psi_correlations.csv")
    return save(fig, 7, out)


def tables(means, flags, panels, budgets, out):
    protocol, monitor = [], []
    for ds, name in DS.items():
        for p in ["S1", "S2", "S3"]:
            if p not in means[ds].index:
                continue
            v = means[ds].loc[p]
            protocol.append(
                f"{name if p == 'S1' else ''} & {p} & {v.edi:.4f} & "
                + f"{v.rank_drift:.4f} & {v.retained:.2f}"
                + r" \\"
            )
        cells = [name]
        for p in ["S1", "S2", "S3"]:
            if p not in flags[ds, 80].index:
                cells.append("--")
                continue
            v = flags[ds, 80].loc[p]
            cells.append(
                f"{v['sum']:,.0f}/{v['size']:,.0f} [{v.missing:.0f}] "
                + rf"({v.fraction*100:.1f}\%)"
            )
        monitor.append(" & ".join(cells) + r" \\")
        if ds != "quic22":
            protocol.append(r"\addlinespace")
    for file, name, rows in [
        ("protocol_means", "protocolrows", protocol),
        ("monitor_main", "monitorrows", monitor),
        ("frozen_periods", "frozenrows", period_rows(panels)),
        ("temporal_budgets", "budgetrows", budget_rows(budgets)),
        ("support_contrasts", "supportrows", support_rows()),
    ]:
        content = "\\newcommand{\\" + name + "}{%\n" + "\n".join(rows) + "\n}\n"
        (out / (file + ".tex")).write_text(content, encoding="ascii")


def build_displays(destination):
    destination = Path(destination)
    (destination / "figures").mkdir(parents=True, exist_ok=True)
    out = destination / "tables"
    out.mkdir(parents=True, exist_ok=True)
    means, deltas, flags, panels = collect(out)
    budgets = temporal_budgets()
    panels.to_csv(out / "periods_and_contrasts.csv", index=False)
    budgets.to_csv(out / "temporal_budgets.csv", index=False)
    pd.concat(means, names=["dataset", "protocol"]).to_csv(out / "protocol_means.csv")
    pd.concat(flags, names=["dataset", "percentile", "protocol"]).to_csv(
        out / "flags_by_protocol.csv"
    )
    pd.DataFrame(deltas).to_csv(
        out / "normalization_contrasts.csv", index_label="setting"
    )
    tables(means, flags, panels, budgets, out)
    return (
        protocol_figure(means, destination),
        contrasts(deltas, destination),
        associations(destination),
        monitor(flags, destination),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    build_displays(parser.parse_args().out)
