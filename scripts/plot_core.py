#!/usr/bin/env python3
"""Draw protocol, normalization and monitor results from aggregate tables."""

from __future__ import annotations

from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_LABELS = {
    "tls_year22": "TLS-Year22",
    "quicext25": "QUICEXT-25",
    "quic22": "QUIC22",
}
PROTOCOL_LABELS = {
    "S1_in_time": "S1",
    "S2_forward_time": "S2",
    "S3_rolling_window": "S3",
}
PROTOCOL_COLORS = {
    "S1_in_time": "#3B6FB6",
    "S2_forward_time": "#E07A3F",
    "S3_rolling_window": "#2A9D8F",
}


def _configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            # Embed TrueType outlines in PDF output rather than Type 3 glyphs.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    paths: list[Path] = []
    for suffix in ("pdf", "png"):
        path = output_dir / f"{stem}.{suffix}"
        metadata = {"Creator": Path(__file__).name}
        if suffix == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03, metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths


def protocol_tradeoff(tables: Path, output_dir: Path) -> list[Path]:
    predictive = pd.read_csv(tables / "predictive_by_protocol_model.csv")
    stability = pd.read_csv(tables / "shap_protocol.csv")
    f1 = (
        predictive.groupby(["dataset_id", "protocol_id"], as_index=False)
        .agg(mean_macro_f1=("macro_f1_mean", "mean"))
    )
    datasets = ["tls_year22", "quicext25", "quic22"]
    protocols = ["S1_in_time", "S2_forward_time", "S3_rolling_window"]
    x = np.arange(len(datasets), dtype=float)
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.75), constrained_layout=True)
    for offset, protocol in enumerate(protocols):
        positions = x + (offset - 1) * width
        f1_values: list[float] = []
        edi_values: list[float] = []
        for dataset in datasets:
            f1_row = f1[(f1.dataset_id == dataset) & (f1.protocol_id == protocol)]
            edi_row = stability[
                (stability.dataset_id == dataset) & (stability.protocol_id == protocol)
            ]
            f1_values.append(float(f1_row.mean_macro_f1.iloc[0]) if len(f1_row) else np.nan)
            edi_values.append(float(edi_row.mean_edi.iloc[0]) if len(edi_row) else np.nan)
        for ax, values in zip(axes, (f1_values, edi_values)):
            bars = ax.bar(
                positions,
                values,
                width,
                label=PROTOCOL_LABELS[protocol],
                color=PROTOCOL_COLORS[protocol],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.012,
                        f"{value:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        rotation=90,
                    )
    axes[0].set_title("(a) Predictive performance")
    axes[0].set_ylabel("Mean macro-F1 across core models")
    axes[0].set_ylim(0, 1.0)
    axes[1].set_title("(b) Explanation drift")
    axes[1].set_ylabel("Mean SHAP EDI (lower is more stable)")
    axes[1].set_ylim(0, 0.29)
    for ax in axes:
        ax.set_xticks(x, [DATASET_LABELS[d] for d in datasets])
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    axes[0].legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    return _save(fig, output_dir, "revision_protocol_tradeoff")


def normalization_robustness(tables: Path, output_dir: Path) -> list[Path]:
    frame = pd.read_csv(tables / "normalization_protocol.csv")
    frame = frame[frame.dataset_id.isin(["tls_year22", "quicext25"])].copy()
    labels = {
        "q90_clip": "q90",
        "q95_clip": "q95",
        "q99_clip": "q99",
        "calibration_minmax": "Min-max",
        "calibration_ecdf": "ECDF",
        "without_w1": "No $W_1$",
    }
    order = list(labels)
    fig, ax = plt.subplots(figsize=(3.55, 2.45), constrained_layout=True)
    x = np.arange(len(order))
    for dataset, marker, color in (
        ("tls_year22", "o", "#3B6FB6"),
        ("quicext25", "s", "#E07A3F"),
    ):
        selected = frame[frame.dataset_id == dataset].set_index("normalization_id")
        values = [float(selected.loc[item, "s3_minus_s2_mean_edi"]) for item in order]
        ax.plot(
            x,
            values,
            marker=marker,
            linewidth=1.5,
            markersize=4,
            color=color,
            label=DATASET_LABELS[dataset],
        )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x, [labels[item] for item in order], rotation=25, ha="right")
    ax.set_ylabel("S3 minus S2 mean EDI")
    ax.set_title("EDI normalization sensitivity")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.legend(frameon=False)
    return _save(fig, output_dir, "revision_normalization_robustness")


def monitor_thresholds(monitor_dir: Path, output_dir: Path) -> list[Path]:
    frame = pd.read_csv(monitor_dir / "monitor_percentile_summary.csv")
    datasets = ["tls_year22", "quicext25", "quic22"]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), sharey=True, constrained_layout=True)
    for ax, dataset in zip(axes, datasets):
        selected = frame[frame.dataset_id == dataset].sort_values("percentile")
        ax.plot(
            selected.percentile,
            selected.baseline_validation_rate,
            marker="o",
            color="#3B6FB6",
            linewidth=1.4,
            markersize=3.5,
            label="Held-out S1",
        )
        ax.plot(
            selected.percentile,
            selected.temporal_shift_rate,
            marker="s",
            color="#E07A3F",
            linewidth=1.4,
            markersize=3.5,
            label="Temporal",
        )
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_xticks([60, 70, 80, 90, 95])
        ax.set_ylim(0, 0.68)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    axes[0].set_ylabel("Threshold-exceedance rate")
    axes[1].set_xlabel("S1 calibration percentile")
    axes[0].legend(frameon=False, loc="upper right")
    return _save(fig, output_dir, "revision_monitor_thresholds")


