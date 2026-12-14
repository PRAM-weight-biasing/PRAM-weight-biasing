"""Supplementary figure for reviewer comment 15 (stuck-at faults), from the stage 2 results. PNG only.

    cd src && python -m resnet18_stuck_fault.plot_supp

  figures/figS_stuck_fault.png      2 rows x 3 columns, panels (a)-(f)

Rows: stuck-at-high (cell fixed at 25 uS) / stuck-at-low (cell fixed at 0.1 uS). Random fault positions,
10 repetitions with new positions each; line = mean.
Columns:
  1  accuracy at 1 month vs stuck-cell percentage, drift only (noise [0, 0, 0])
  2  the same with all noise sources (noise [1, 1, 1], the "+ program noise" condition of Fig. S7)
  3  accuracy at 1 month vs stuck-cell percentage for the DRR pruning ratios, all noise sources;
     solid = Naive + GDC (DRR alone), dashed = DCM (hybrid)

Methods and colors follow Fig. 7 of the paper (Original = Naive + GDC without DRR, DRR = Naive + GDC with
DRR-40%, DCM, DCM+DRR = DCM with DRR-40%, pDCM+DRR = pDCM 66% with DRR-40%); DRR-ratio colors follow Fig. 6.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from resnet18_stuck_fault.plot_stage2 import MIN_REP, TIMES, all_levels, curve, load, x_positions

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures", "figS_stuck_fault.png")

for font in ("arial.ttf", "arialbd.ttf"):
    path = os.path.join("/mnt/c/Windows/Fonts", font)
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

BLACK, BLUE, ORANGE, YELLOW, PURPLE = "#000000", "#0072BD", "#D95319", "#EDB120", "#7E2F8E"   # MATLAB order
METHODS = {                                   # label: (mapping, model, color)
    "Original": ("naive", "original", BLACK),
    "DRR": ("naive", "drr40", BLUE),
    "DCM": ("DCM", "original", ORANGE),
    "DCM+DRR": ("DCM", "drr40", YELLOW),
    "pDCM+DRR": ("pDCM66", "drr40", PURPLE),
}
DRR_RATIOS = {"Original": ("original", BLACK), "DRR 20%": ("drr20", ORANGE), "DRR 40%": ("drr40", YELLOW),
              "DRR 60%": ("drr60", PURPLE)}
DRR_MAPPINGS = {"Naive + GDC": ("naive", "-"), "DCM": ("DCM", "--")}
FAULTS = {"high": "Stuck-at-high", "low": "Stuck-at-low"}
DRIFT_ONLY, ALL_NOISE = "0, 0, 0", "1, 1, 1"
T_EVAL = "1 month"
BASELINE = 93.07
LABEL = dict(fontsize=20, fontweight="bold")
LINE = dict(marker="o", markersize=7, linewidth=2.4)


def frame(ax):
    ax.grid(color="#b0b0b0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=17, width=1.4, length=5)
    for side in ax.spines.values():
        side.set_linewidth(1.4)


def fault_axis(ax, levels):
    ax.set_xscale("log")
    ax.set_xticks(x_positions(levels))
    ax.set_xticklabels(["0"] + [f"{v:g}" for v in levels])
    ax.minorticks_off()
    ax.set_xlabel("Stuck cells (%)", **LABEL)


def accuracy_panel(ax, data, fault, noise, lines):
    """lines: [(mapping, model, color, linestyle)]"""
    levels = all_levels(data, fault)
    for mapping, model, color, style in lines:
        table = curve(data, noise, mapping, model, fault, TIMES[T_EVAL])
        ax.plot(x_positions(levels), table.mean().to_numpy(), color=color, linestyle=style, **LINE)
    ax.axhline(BASELINE, color="#404040", linewidth=1.2, linestyle=(0, (5, 4)))
    ax.text(0.98, BASELINE + 1.5, "Baseline", transform=ax.get_yaxis_transform(), ha="right", fontsize=13,
            color="#404040")
    fault_axis(ax, levels)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"Accuracy at {T_EVAL.replace(' ', '-')} (%)", **LABEL)
    frame(ax)


def main():
    data = load()
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    method_lines = [(mp, model, color, "-") for mp, model, color in METHODS.values()]
    drr_lines = [(mp, model, color, style) for mp, style in DRR_MAPPINGS.values()
                 for model, color in DRR_RATIOS.values()]
    for row, fault in enumerate(FAULTS):
        accuracy_panel(axes[row, 0], data, fault, DRIFT_ONLY, method_lines)
        accuracy_panel(axes[row, 1], data, fault, ALL_NOISE, method_lines)
        accuracy_panel(axes[row, 2], data, fault, ALL_NOISE, drr_lines)

        handles = [Line2D([], [], color=c, label=name, **LINE) for name, (_, _, c) in METHODS.items()]
        for col in (0, 1):
            axes[row, col].legend(handles=handles, loc="lower left", fontsize=13.5, framealpha=0.95,
                                  edgecolor="#b0b0b0")

        handles = [Line2D([], [], color=c, label=name, **LINE) for name, (_, c) in DRR_RATIOS.items()]
        handles += [Line2D([], [], color="#404040", linestyle=style, linewidth=2.4, label=name)
                    for name, (_, style) in DRR_MAPPINGS.items()]
        axes[row, 2].legend(handles=handles, loc="lower left", fontsize=13.5, framealpha=0.95, edgecolor="#b0b0b0",
                            handlelength=2.6)

    titles = ["Drift only", "All noise sources", "DRR ratio (all noise)"]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=34, pad=18)
    for ax, letter in zip(axes.flat, "abcdef"):
        ax.text(0.97, 0.80, f"({letter})", transform=ax.transAxes, ha="right", fontsize=22, fontweight="bold")
    fig.tight_layout(w_pad=2.0, h_pad=2.2, rect=(0.05, 0, 1, 1))
    for row, fault in enumerate(FAULTS):
        box = axes[row, 0].get_position()
        fig.text(0.022, (box.y0 + box.y1) / 2, FAULTS[fault], rotation=90, va="center", ha="center", fontsize=38)
    fig.savefig(OUT, dpi=300)
    print("saved", OUT, f"({MIN_REP} repetitions)")


if __name__ == "__main__":
    main()
