"""Stage 2 figure: accuracy vs. time (log) for the DRR models.

One column per fine-tuning lr, one row per IO condition. Lines are pruning ratios
(plus the vanilla model and, where it was run, the control retrained without pruning, ratio 0); the shaded band is mean +/- 1 std over repetitions.

    cd src && python -m densenet121.plot_stage2
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, NullFormatter
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

VANILLA = "vanilla-Densenet121"
SW_BASELINE = 94.06                    # S/W (digital) test accuracy of the vanilla model, %
SW_STYLE = dict(color="#0b0b0b", linewidth=1.0, linestyle=(0, (5, 3)))
LRS = [1e-4, 5e-5, 1e-5]
PRUNINGS = [0.2, 0.4, 0.6, 0.8]
IO_ROWS = [("True", "Ideal IO"), ("False", "Non-ideal IO (DAC 7 / ADC 9 bit)")]

# four distinct hues (validated on all pairs; markers are the secondary encoding); vanilla is neutral
COLORS = {0.0: "#7a52c7", 0.2: "#2a78d6", 0.4: "#e34948", 0.6: "#008300", 0.8: "#eda100"}
MARKERS = {0.0: "v", 0.2: "o", 0.4: "s", 0.6: "^", 0.8: "D"}
CONTROL = 0.0                          # same retraining without pruning (run for lr 1e-4 only)
VANILLA_COLOR = "#52514e"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

MAJOR_TICKS = [1e0, 1e3, 1e6, 1e9]                 # labelled as powers of 10
MINOR_TICKS = [10.0 ** k for k in range(10)]       # one unlabelled tick per decade


def load(results_dir, ideal_io):
    """mean / population std / number of reps per (model, time) from the raw per-rep csv."""
    # drift noise 1 only: the other noise levels (stage 5) and the fixed-alpha run are separate files
    paths = [p for p in glob.glob(os.path.join(glob.escape(os.path.join(results_dir, "raw")),
                                               f"results_naive_gdc-True_io-{ideal_io}_noise-[[]0, 0, 1[]]_*.csv"))
             if not p.endswith("_alpha-fixed.csv")]
    if not paths:
        return None
    raw = pd.concat([pd.read_csv(p) for p in paths])
    stats = raw.groupby(["model", "Time (s)"])["Accuracy"].agg(
        mean="mean", std=lambda x: x.std(ddof=0), n="count").reset_index()
    return stats


def parse(model_name):
    m = re.search(r"_p([\d.]+)_lr([\d.e-]+)$", model_name)
    return (float(m.group(1)), float(m.group(2))) if m else None


def draw(ax, df, color, marker, label, linestyle="-"):
    df = df.sort_values("Time (s)")
    ax.fill_between(df["Time (s)"], df["mean"] - df["std"], df["mean"] + df["std"],
                    color=color, alpha=0.16, linewidth=0)
    return ax.plot(df["Time (s)"], df["mean"], color=color, marker=marker, markersize=4.5,
                   linewidth=1.8, linestyle=linestyle,
                   markeredgecolor=color if marker == "x" else "white",
                   markeredgewidth=1.2 if marker == "x" else 0.6, label=label)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--out", default=os.path.join(HERE, "figures", "stage2_drr_accuracy_vs_time"))
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig, axes = plt.subplots(len(IO_ROWS), len(LRS), figsize=(11, 6.4), sharex=True, sharey=True)
    handles = {}
    n_reps = set()

    for r, (ideal_io, io_label) in enumerate(IO_ROWS):
        stats = load(args.results_dir, ideal_io)
        for c, lr in enumerate(LRS):
            ax = axes[r, c]
            ax.set_xscale("log")
            ax.set_xticks(MAJOR_TICKS)
            ax.set_xticks(MINOR_TICKS, minor=True)
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(10 ** -0.4, 10 ** 9.4)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.axhline(SW_BASELINE, zorder=1.5, **SW_STYLE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                mantissa, exponent = f"{lr:.0e}".split("e")
                ax.set_title(f"Fine-tuning lr = {mantissa}e{int(exponent)}", fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"{io_label}\nAccuracy (%)")
            if r == len(IO_ROWS) - 1:
                ax.set_xlabel("Time after programming (s)")

            drawn = 0
            if stats is not None:
                van = stats[stats["model"] == VANILLA]
                if len(van):
                    handles["vanilla"] = draw(ax, van, VANILLA_COLOR, "x", "vanilla (no pruning)", "--")
                    n_reps.update(van["n"])
                for model in stats["model"].unique():
                    spec = parse(model)
                    if spec is None or abs(spec[1] - lr) > 1e-12 or spec[0] not in COLORS:
                        continue
                    df = stats[stats["model"] == model]
                    handles[spec[0]] = draw(ax, df, COLORS[spec[0]], MARKERS[spec[0]],
                                            "retraining only (ratio 0)" if spec[0] == CONTROL
                                            else f"pruning ratio {spec[0]:g}")
                    n_reps.update(df["n"])
                    drawn += spec[0] in PRUNINGS
            if drawn < len(PRUNINGS):
                ax.text(0.03, 0.05, f"{drawn}/{len(PRUNINGS)} pruning ratios run",
                        transform=ax.transAxes, fontsize=8, color=INK_MUTED)

    order = [k for k in ["vanilla", CONTROL] + PRUNINGS if k in handles]
    sw = Line2D([], [], label=f"S/W baseline ({SW_BASELINE:.2f} %)", **SW_STYLE)
    two_rows = len(order) + 1 > 6                      # with the control the legend does not fit on one row
    fig.legend([sw] + [handles[k] for k in order], [sw.get_label()] + [handles[k].get_label() for k in order],
               loc="upper center", ncol=two_rows and 4 or len(order) + 1, frameon=False,
               bbox_to_anchor=(0.5, 0.97 if two_rows else 0.96))
    reps = f"{min(n_reps)}" if len(n_reps) == 1 else f"{min(n_reps)}-{max(n_reps)}"
    fig.suptitle("DenseNet-121 / CIFAR-10, naive mapping + GDC: accuracy under PCM drift "
                 f"(line: mean, band: ±1 std, {reps} repetitions)", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91 if two_rows else 0.94))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(f"{args.out}.png", dpi=200)
    print(f"saved {args.out}.png  (repetitions per model: {reps})")


if __name__ == "__main__":
    main()
