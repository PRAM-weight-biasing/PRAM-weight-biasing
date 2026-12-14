"""Stage 1 pilot figure, from results/stage1/raw/*.csv. PNG only.

    cd src && python -m resnet18_stuck_fault.plot_pilot

  stage1_pilot.png   accuracy vs stuck-cell percentage, Original model, noise [0, 0, 0], 3 repetitions;
                     columns = SA-high / SA-low, color / marker = mapping,
                     solid + filled = 1 s, dashed + open = 1 year.

Line = mean over repetitions, band = +/- 1 std (drawn for 1 s only). The f = 0 point is drawn at the left end
of the log axis (tick label "0"). Prints the table of means.
"""
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

GRAY, GREEN = "#52514e", "#008300"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAPPING_STYLE = {"naive": (GRAY, "x"), "DCM": (GREEN, "^")}
MAPPING_LABEL = {"naive": "Naive + GDC", "DCM": "DCM"}
FAULT_LABEL = {"high": "SA-high (stuck at 25 µS)", "low": "SA-low (stuck at 0.1 µS)"}
TIMES = {"1 s": 1.0, "1 year": 31104000.0}
NOISE = "[0, 0, 0]"
MODEL = "vanilla-Resnet18"
SW = 93.07


def load():
    frames = []
    pattern = os.path.join(HERE, "results", "stage1", "raw", "results_*noise-" + glob.escape(NOISE) + "_*.csv")
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        m = re.match(r"results_(\w+?)_gdc.*_distortion-0\.0_.*_fault-(\w+)-([\d.]+)\.csv", base)
        if m is None or m.group(1) not in MAPPING_STYLE:
            continue
        raw = pd.read_csv(path, float_precision="round_trip")
        raw["mapping"], raw["fault"], raw["f"] = m.group(1), m.group(2), float(m.group(3))
        frames.append(raw[raw["model"] == MODEL])
    return pd.concat(frames, ignore_index=True)


def main():
    data = load()
    stat = data.groupby(["mapping", "fault", "f", "Time (s)"])["Accuracy"].agg(["mean", "std", "count"]).reset_index()
    print(stat[stat["Time (s)"].isin(TIMES.values())].round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, fault in zip(axes, ("high", "low")):
        levels = sorted(stat.loc[stat["fault"] == fault, "f"].unique())
        x_zero = levels[0] / 10 ** 0.5
        for mapping, (color, marker) in MAPPING_STYLE.items():
            for label, t in TIMES.items():
                sel = stat[(stat["mapping"] == mapping) & (stat["Time (s)"] == t)]
                zero = sel[sel["fault"] == "none"]
                cur = sel[sel["fault"] == fault].sort_values("f")
                x = np.r_[x_zero, cur["f"].to_numpy()]
                y = np.r_[zero["mean"].to_numpy(), cur["mean"].to_numpy()]
                s = np.r_[zero["std"].to_numpy(), cur["std"].to_numpy()]
                first = label == "1 s"
                ax.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2,
                        linestyle="-" if first else "--",
                        markerfacecolor=color if first else "white", markeredgewidth=1.6)
                if first:
                    ax.fill_between(x, y - s, y + s, color=color, alpha=0.15, linewidth=0)
        ax.axhline(SW, color=INK_MUTED, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xticks([x_zero] + levels)
        ax.set_xticklabels(["0"] + [f"{v:g}" for v in levels])
        ax.minorticks_off()
        ax.set_xlabel("Stuck cells (%)", color=INK)
        ax.set_title(FAULT_LABEL[fault], color=INK, fontsize=11)
        ax.set_ylim(0, 100)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)", color=INK)
    axes[0].text(0.99, SW + 1.2, "S/W 93.07%", transform=axes[0].get_yaxis_transform(), ha="right",
                 fontsize=8, color=INK_MUTED)

    handles = [Line2D([], [], color=c, marker=m, markersize=7, linewidth=2, label=MAPPING_LABEL[k])
               for k, (c, m) in MAPPING_STYLE.items()]
    handles += [Line2D([], [], color=INK_MUTED, linewidth=2, linestyle="-", label="1 s"),
                Line2D([], [], color=INK_MUTED, linewidth=2, linestyle="--", marker="o", markerfacecolor="white",
                       markersize=6, label="1 year")]
    axes[0].legend(handles=handles, loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Pilot: Original ResNet-18, noise [0, 0, 0], 3 repetitions", color=INK, fontsize=11)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "stage1_pilot.png")
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
