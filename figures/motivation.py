"""Draw the hypothetical SHAP feature rankings for the two months in Figure 1."""
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["axes.labelweight"] = "bold"
mpl.rcParams["axes.titleweight"] = "bold"
mpl.rcParams["figure.titleweight"] = "bold"

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

# Both panels use the same dimensions and horizontal scale.
FIG_WIDTH = 3.5
FIG_HEIGHT = 2.8

fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH * 2, FIG_HEIGHT), sharey=False)

# Hypothetical feature scores for the two time points.
features_t1 = [
    "BYTES_REV", "DURATION", "PACKETS", "IPT_BIN1",
    "PSIZE_BIN2", "PPI_LEN", "PSIZE_BIN4", "BYTES",
    "PACKETS_REV", "IPT_BIN3",
]
values_t1 = [0.42, 0.35, 0.28, 0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07]

features_t2 = [
    "DURATION", "PACKETS", "IPT_BIN3", "BYTES_REV",
    "PPI_LEN", "PSIZE_BIN5", "PSIZE_BIN4", "IPT_BIN1",
    "PSIZE_BIN2", "BYTES",
]
values_t2 = [0.38, 0.33, 0.27, 0.21, 0.19, 0.16, 0.14, 0.10, 0.08, 0.06]

# Apply the same membership-change color at both endpoints.
top5_t1 = set(features_t1[:5])
top5_t2 = set(features_t2[:5])

def get_colors(features, top5_self, top5_other):
    colors = []
    for f in features:
        if f in top5_self and f in top5_other:
            colors.append("#4DAF4A")  # green: stable
        elif f in top5_self.symmetric_difference(top5_other):
            colors.append("#E41A1C")  # red: entered/exited top-5
        else:
            colors.append("#377EB8")  # blue: outside top-5
    return colors

colors_t1 = get_colors(features_t1, top5_t1, top5_t2)
colors_t2 = get_colors(features_t2, top5_t2, top5_t1)
hatches = {"#4DAF4A": "", "#E41A1C": "///", "#377EB8": ".."}

# Plot T1
ax1 = axes[0]
y_pos = np.arange(len(features_t1))[::-1]
bars1 = ax1.barh(y_pos, values_t1, color=colors_t1, edgecolor="#333333", linewidth=0.3, height=0.7)
for bar, color in zip(bars1, colors_t1):
    bar.set_hatch(hatches[color])
ax1.set_yticks(y_pos)
ax1.set_yticklabels(features_t1, fontsize=7, fontfamily="monospace")
ax1.set_xlabel("Mean |SHAP|", fontsize=8)
ax1.set_title("Month 1", fontsize=9)
ax1.set_xlim(0, 0.50)
ax1.tick_params(axis="x", labelsize=7)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Plot T2
ax2 = axes[1]
y_pos2 = np.arange(len(features_t2))[::-1]
bars2 = ax2.barh(y_pos2, values_t2, color=colors_t2, edgecolor="#333333", linewidth=0.3, height=0.7)
for bar, color in zip(bars2, colors_t2):
    bar.set_hatch(hatches[color])
ax2.set_yticks(y_pos2)
ax2.set_yticklabels(features_t2, fontsize=7, fontfamily="monospace")
ax2.set_xlabel("Mean |SHAP|", fontsize=8)
ax2.set_title("Month 7", fontsize=9)
ax2.set_xlim(0, 0.50)
ax2.tick_params(axis="x", labelsize=7)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Legend
stable_patch = mpatches.Patch(facecolor="#4DAF4A", edgecolor="#333333", label="Top five in both months")
shifted_patch = mpatches.Patch(facecolor="#E41A1C", edgecolor="#333333", hatch="///", label="Top five in one month")
other_patch = mpatches.Patch(facecolor="#377EB8", edgecolor="#333333", hatch="..", label="Top five in neither month")
fig.legend(
    handles=[stable_patch, shifted_patch, other_patch],
    loc="lower center",
    ncol=3,
    fontsize=7,
    frameon=False,
    bbox_to_anchor=(0.5, -0.02),
)

fig.suptitle("Hypothetical example: similar macro-F1, different feature rankings", fontsize=10)
fig.tight_layout(rect=(0, .055, 1, 1), pad=.65)
plt.savefig(args.output, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
plt.close()
print("Saved", args.output)
