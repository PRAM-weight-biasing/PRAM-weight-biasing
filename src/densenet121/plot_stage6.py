"""Stage 6 figure: relative array energy, model (pruning ratio) x mapping.

    cd src && python -m densenet121.plot_stage6

Rows: DenseNet-121 and, if results/power/array_energy_resnet18.csv exists, ResNet-18 (same script, same batch).
Columns: the two input scales of run_power.py. Energy is relative to vanilla + naive of the same network.
Pruning ratio 0 is the control: the same retraining without pruning (DenseNet-121 only).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

GRAY, BLUE, GREEN, YELLOW = "#52514e", "#2a78d6", "#008300", "#eda100"       # mapping colours of stages 3-5
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAPPINGS = [("naive", "naive", GRAY), ("pDCM33", "pDCM33", BLUE), ("pDCM66", "pDCM66", YELLOW), ("DCM", "DCM", GREEN)]
SCALES = [("relative_batchmax", "Input scale: batch max (method of the ResNet-18 paper figures)"),
          ("relative_vectormax", "Input scale: per-vector max (as in the inference simulation)")]
NETWORKS = [("DenseNet-121", "array_energy.csv", "vanilla-Densenet121", "Densenet121_p{p}_lr0.0001"),
            ("ResNet-18", "array_energy_resnet18.csv", "vanilla-Resnet18", "Resnet18_p{p}")]
PRUNINGS = [None, 0.0, 0.2, 0.4, 0.6, 0.8]        # None = vanilla, 0.0 = control (retraining only)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--power-dir", default=os.path.join(HERE, "results", "power"))
    parser.add_argument("--out", default=os.path.join(HERE, "figures", "stage6_array_energy"))
    args = parser.parse_args()

    networks = [n for n in NETWORKS if os.path.exists(os.path.join(args.power_dir, n[1]))]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig, axes = plt.subplots(len(networks), len(SCALES), figsize=(12, 3.5 * len(networks)), sharex=True,
                             sharey=True, squeeze=False)
    width = 0.2
    for r, (network, file_name, vanilla, pattern) in enumerate(networks):
        df = pd.read_csv(os.path.join(args.power_dir, file_name)).set_index(["model", "mapping"])
        for c, (column, scale_label) in enumerate(SCALES):
            ax = axes[r, c]
            for k, (mapping, label, color) in enumerate(MAPPINGS):
                for i, pruning in enumerate(PRUNINGS):
                    model = vanilla if pruning is None else pattern.format(p=f"{pruning:.1f}")
                    if (model, mapping) not in df.index:
                        continue
                    value = df.loc[(model, mapping), column]
                    x = i + (k - 1.5) * width
                    ax.bar(x, value, width=width - 0.03, color=color, label=label if i == 0 else None)
                    ax.text(x, value, f"{value:.2f}", ha="center", va="bottom", fontsize=6, color=INK, rotation=90)
            ax.axhline(1.0, color=INK_MUTED, linewidth=0.6, linestyle=(0, (2, 3)), zorder=0.5)
            ax.set_xticks(range(len(PRUNINGS)))
            ax.set_xticklabels(["vanilla", "0\n(retraining only)", "20", "40", "60", "80"])
            if (pattern.format(p="0.0"), "naive") not in df.index:
                ax.text(1, 0.3, "not run", ha="center", fontsize=7.5, color=INK_MUTED)
            ax.grid(True, axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(scale_label, fontsize=9.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"{network}\nRelative array energy")
            if r == len(networks) - 1:
                ax.set_xlabel("Pruning ratio before retraining (%)")
    axes[0, 0].set_ylim(0, axes[0, 0].get_ylim()[1] * 1.08)       # y axis is shared
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(MAPPINGS), frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Array proxy energy relative to vanilla + naive of the same network "
                 "(pulse-width inputs, 10,000 test images, batch 200)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(f"{args.out}.png", dpi=200)
    print(f"saved {args.out}.png")


if __name__ == "__main__":
    main()
