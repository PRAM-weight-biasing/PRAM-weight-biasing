"""Figures for stage 2 (programming error split), stage 3 (read noise split) and stage 5 (programming error
without drift coefficient variation), from results/raw/*.csv. PNG only.

    cd src && python -m resnet18_prog_noise.plot_split

  stage2_accuracy_original.png   accuracy vs p for the Original model only (three mappings),
  stage2_accuracy_drr40.png      and for the DRR-40% model only; rows = condition A [p, 0, 1] / B [p, 1, 1],
                                 columns = 1 day / 1 month / 1 year
  stage2_accuracy_vs_prog.png    both models in one figure (solid = Original, dashed = DRR-40%)
  stage2_diff_vs_naive.png       (mapping - Naive + GDC) of the same model, paired over seeds, with crossover p*
  stage3_accuracy_original.png, stage3_accuracy_drr40.png, stage3_accuracy_vs_read.png
                                 the same three figures along r, condition R [0, r, 1]      (once stage 3 has run)
  stage3_diff_vs_naive.png       same difference plot along r                               (once stage 3 has run)
  stage5_accuracy_original.png, stage5_accuracy_drr40.png
                                 accuracy vs p, condition C [p, 0, 0]                       (once stage 5 has run)
  stage5_diff_vs_naive.png       difference plot along p for condition C (solid), with condition A [p, 0, 1]
                                 of stage 2 as thin dashed lines                            (once stage 5 has run)

Color / marker = mapping. In the figure with both models: solid + filled = Original, dashed + open = DRR-40%
(as in src/densenet121/plot_stages.py) and the band is drawn for Original only.
Line = mean over repetitions, band = +/- 1 std (accuracy) or +/- 2 SEM of the paired difference.
A crossover is the linear interpolation between the two adjacent levels where the mean difference changes sign.
Prints the crossover table.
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

GRAY, GREEN, YELLOW = "#52514e", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAPPING_STYLE = {"naive": (GRAY, "x"), "pDCM66": (YELLOW, "s"), "DCM": (GREEN, "^")}
MAPPING_LABEL = {"naive": "Naive + GDC", "pDCM66": "pDCM 66%", "DCM": "DCM"}
MODELS = {"Original": "vanilla-Resnet18", "DRR-40%": "Resnet18_p0.4"}
SW = {"Original": 93.07, "DRR-40%": 92.81}           # S/W accuracy printed by the runs
TIMES = {"1 day": 86400.0, "1 month": 2592000.0, "1 year": 31104000.0}
DISTORTION = {"0.0": "DCM", "0.3": "pDCM66", "0.7": "pDCM33"}
MIN_REP = 10                                           # repetitions per method (seed 42..51)


def load():
    frames = []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "raw", "results_*.csv"))):
        base = os.path.basename(path)
        method = re.match(r"results_(\w+?)_gdc", base).group(1)
        mapping = "naive" if method == "naive" else DISTORTION[re.search(r"distortion-([\d.]+)_", base).group(1)]
        p, r, d = [float(v) for v in re.search(r"noise-\[(.*?)\]", base).group(1).split(",")]
        raw = pd.read_csv(path, float_precision="round_trip")
        raw["mapping"], raw["p"], raw["r"], raw["d"] = mapping, p, r, d
        frames.append(raw)
    data = pd.concat(frames, ignore_index=True)
    # stage 4 adds other DRR models to the same files; this script draws the two models of stages 2-3 only
    data = data[data.model.isin(MODELS.values()) & data.mapping.isin(MAPPING_STYLE)]
    # keep only finished conditions: every stored (model, mapping) of the condition has MIN_REP repetitions
    # and all six methods are there (a condition that is still running would otherwise be drawn half-done)
    n = data.groupby(["p", "r", "d", "model", "mapping"]).rep.nunique()
    cond = n.groupby(level=["p", "r", "d"]).agg(["min", "count"])
    done = cond[(cond["min"] >= MIN_REP) & (cond["count"] == len(MODELS) * len(MAPPING_STYLE))].index
    skipped = [c for c in cond.index if c not in done]
    if skipped:
        print("not finished, left out:", [list(c) for c in skipped])
    keep = pd.MultiIndex.from_frame(data[["p", "r", "d"]]).isin(done)
    return data[keep & (data.rep < MIN_REP)].reset_index(drop=True)


def sweep(data, axis, fixed, d=1.0):
    """Rows of one split: axis = 'p' (fixed = read scale) or 'r' (fixed = prog scale); d = drift scale."""
    other = "r" if axis == "p" else "p"
    return data[(data[other] == fixed) & (data.d == d)]


def clean(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def set_xticks(ax, levels):
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{v:g}" for v in levels])
    ax.set_xlim(min(levels) - 0.06, max(levels) + 0.06)


def draw(ax, x, mean, band, mapping, drr):
    """drr=True: dashed line, open marker, no band (second model in a figure that shows both models)."""
    color, marker = MAPPING_STYLE[mapping]
    if not drr:                       # six overlapping bands would hide the lines
        ax.fill_between(x, mean - band, mean + band, color=color, alpha=0.13, linewidth=0)
    open_marker = drr or marker == "x"
    ax.plot(x, mean, color=color, marker=marker, markersize=5, linewidth=1.7, linestyle=(0, (4, 2)) if drr else "-",
            markerfacecolor="white" if drr else color, markeredgecolor=color if open_marker else "white",
            markeredgewidth=1.2 if open_marker else 0.6)


def legend(fig, mappings, both_models=True, **kw):
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], linewidth=1.7, markersize=5,
                      markeredgecolor=MAPPING_STYLE[m][0] if MAPPING_STYLE[m][1] == "x" else "white",
                      label=MAPPING_LABEL[m]) for m in mappings]
    if both_models:
        handles += [Line2D([], [], color=INK_MUTED, linewidth=1.7, label="Original"),
                    Line2D([], [], color=INK_MUTED, linewidth=1.7, linestyle=(0, (4, 2)), marker="o", markersize=5,
                           markerfacecolor="white", markeredgecolor=INK_MUTED, label="DRR-40%")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=len(handles), **kw)


def fig_accuracy(data, axis, rows, xlabel, fname, models=None):
    """rows = [(row title, fixed value of the other noise scale, y limits[, drift scale = 1])].
    Each row has its own levels and y range.

    models = None draws both models in one figure; models = ["DRR-40%"] draws that model alone (solid lines,
    bands, its own S/W baseline, model name in the figure title).
    """
    models = models or list(MODELS)
    single = len(models) == 1
    sw = SW[models[0]]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10.2, 3.1 * len(rows) + 0.5), sharey="row", squeeze=False)
    for i, (row_title, fixed, ylim, *rest) in enumerate(rows):
        s = sweep(data, axis, fixed, *rest)
        levels = sorted(s[axis].unique())
        for j, (t_label, t) in enumerate(TIMES.items()):
            ax = axes[i][j]
            st = s[s["Time (s)"] == t]
            for model_label in models:
                for mapping in MAPPING_STYLE:
                    g = st[(st.model == MODELS[model_label]) & (st.mapping == mapping)].groupby(axis)["Accuracy"]
                    if g.ngroups == 0:
                        continue
                    mean, std = g.mean(), g.std(ddof=0)
                    draw(ax, mean.index.to_numpy(), mean.to_numpy(), std.to_numpy(), mapping,
                         drr=not single and model_label != "Original")
            ax.axhline(sw, color=INK, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1.5)
            if i == 0:
                ax.set_title(f"After {t_label}", fontsize=10, color=INK)
            if i == 0 and j == 0:
                ax.annotate("Baseline (S/W)", (levels[0], sw), xytext=(0, 3), textcoords="offset points",
                            fontsize=7.5, color=INK_MUTED, va="bottom")
            if j == 0:
                ax.set_ylabel(f"{row_title}\nAccuracy (%)")
            ax.set_xlabel(xlabel)
            set_xticks(ax, levels)
            clean(ax)
        axes[i][0].set_ylim(*ylim)
    legend(fig, list(MAPPING_STYLE), both_models=not single, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    if single:
        fig.text(0.012, 1 - 0.16 / fig.get_figheight(), models[0], fontsize=12, fontweight="bold", color=INK, va="center")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)


def paired_diff(st, model, mapping, axis):
    """mean and SEM of (mapping - naive) over seeds, per level."""
    wide = st[st.model == model].pivot_table(index=[axis, "rep"], columns="mapping", values="Accuracy")
    diff = (wide[mapping] - wide["naive"]).dropna()
    g = diff.groupby(level=0)
    return g.mean(), g.std(ddof=1) / np.sqrt(g.count())


def crossover(mean):
    """First level where the mean difference goes from > 0 to <= 0 (linear interpolation); None if it does not."""
    x, y = mean.index.to_numpy(), mean.to_numpy()
    for k in range(len(x) - 1):
        if y[k] > 0 >= y[k + 1]:
            return x[k] + (x[k + 1] - x[k]) * y[k] / (y[k] - y[k + 1])
    return None


def fig_diff(data, axis, fixed, xlabel, fname, ylim, symbol, d=1.0, compare_d=None):
    """Rows = model, columns = time. Difference to Naive + GDC of the same model.

    compare_d: drift scale of a second condition, drawn as thin dashed lines (mean only) for comparison.
    """
    s = sweep(data, axis, fixed, d)
    s_cmp = None if compare_d is None else sweep(data, axis, fixed, compare_d)
    levels = sorted(s[axis].unique())
    fig, axes = plt.subplots(len(MODELS), 3, figsize=(10.2, 6.6), sharex=True, sharey=True, squeeze=False)
    table = []
    for i, (model_label, model) in enumerate(MODELS.items()):
        for j, (t_label, t) in enumerate(TIMES.items()):
            ax = axes[i][j]
            st = s[s["Time (s)"] == t]
            ax.axhline(0, color=INK, linewidth=1.0)
            notes = []
            for mapping in ("pDCM66", "DCM"):
                mean, sem = paired_diff(st, model, mapping, axis)
                color, marker = MAPPING_STYLE[mapping]
                x = mean.index.to_numpy()
                if s_cmp is not None:
                    ref, _ = paired_diff(s_cmp[s_cmp["Time (s)"] == t], model, mapping, axis)
                    ax.plot(ref.index.to_numpy(), ref, color=color, marker=marker, markersize=4, linewidth=1.1,
                            linestyle=(0, (4, 2)), markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.0)
                ax.fill_between(x, mean - 2 * sem, mean + 2 * sem, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=color, marker=marker, markersize=5, linewidth=1.7, markeredgecolor="white",
                        markeredgewidth=0.6)
                star = crossover(mean)
                clear = [lv for lv, m, e in zip(x, mean, sem) if m > 2 * e]
                table.append([model_label, t_label, mapping, star, max(clear) if clear else None])
                if star is not None:
                    ax.plot([star], [0], linestyle="none", marker="|", markersize=13, markeredgewidth=2.0, color=color, zorder=4)
                    notes.append(f"{MAPPING_LABEL[mapping]}: {symbol}* = {star:.2f}")
                elif mean.iloc[0] > 0:
                    notes.append(f"{MAPPING_LABEL[mapping]}: {symbol}* > {x[-1]:g}")
                else:
                    notes.append(f"{MAPPING_LABEL[mapping]}: below at {symbol} = {x[0]:g}")
            ax.annotate("\n".join(notes), (0.03, 0.05), xycoords="axes fraction", fontsize=8, color=INK, va="bottom")
            if i == 0:
                ax.set_title(f"After {t_label}", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{model_label}\nAccuracy − Naive + GDC (%p)")
            if i == len(MODELS) - 1:
                ax.set_xlabel(xlabel)
            set_xticks(ax, levels)
            clean(ax)
    axes[0][0].set_ylim(*ylim)
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], linewidth=1.7, markersize=5,
                      markeredgecolor="white", label=MAPPING_LABEL[m]) for m in ("pDCM66", "DCM")]
    if s_cmp is not None:
        name = lambda dd: "[p, 0, %g]" % dd if axis == "p" else "[0, r, %g]" % dd
        handles += [Line2D([], [], color=INK_MUTED, linewidth=1.7, label=name(d)),
                    Line2D([], [], color=INK_MUTED, linewidth=1.1, linestyle=(0, (4, 2)), marker="o", markersize=4,
                           markerfacecolor="white", markeredgecolor=INK_MUTED, label=name(compare_d))]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=len(handles), loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)
    out = pd.DataFrame(table, columns=["model", "time", "mapping", f"{symbol}*", f"clear up to {symbol}"])
    print(f"\n{fname}  (difference to Naive + GDC of the same model; clear = mean > 2 SEM)")
    print(out.to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    data = load()
    n = data.groupby(["p", "r", "d", "model", "mapping"]).rep.nunique()
    print(f"conditions x methods: {len(n)}, reps per cell: {sorted(n.unique())}")

    prog_rows = [("[p, 0, 1]", 0.0, (76, 94.5)), ("[p, 1, 1]", 1.0, (72, 94.5))]
    fig_accuracy(data, "p", prog_rows, "Program noise scale p", "stage2_accuracy_original.png", models=["Original"])
    fig_accuracy(data, "p", prog_rows, "Program noise scale p", "stage2_accuracy_drr40.png", models=["DRR-40%"])
    fig_accuracy(data, "p", prog_rows, "Program noise scale p", "stage2_accuracy_vs_prog.png")
    fig_diff(data, "p", 0.0, "Program noise scale p   (noise = [p, 0, 1])", "stage2_diff_vs_naive.png",
             ylim=(-8, 5), symbol="p")

    read_levels = sorted(sweep(data, "r", 0.0).r.unique())
    if len(read_levels) > 2:
        read_rows = [("[0, r, 1]", 0.0, (78, 94.5))]
        fig_accuracy(data, "r", read_rows, "Read noise scale r", "stage3_accuracy_original.png", models=["Original"])
        fig_accuracy(data, "r", read_rows, "Read noise scale r", "stage3_accuracy_drr40.png", models=["DRR-40%"])
        fig_accuracy(data, "r", read_rows, "Read noise scale r", "stage3_accuracy_vs_read.png")
        fig_diff(data, "r", 0.0, "Read noise scale r   (noise = [0, r, 1])", "stage3_diff_vs_naive.png",
                 ylim=(-5, 5), symbol="r")

    if len(sweep(data, "p", 0.0, d=0.0).p.unique()) > 2:
        c_rows = [("[p, 0, 0]", 0.0, (80, 94.5), 0.0)]
        fig_accuracy(data, "p", c_rows, "Program noise scale p", "stage5_accuracy_original.png", models=["Original"])
        fig_accuracy(data, "p", c_rows, "Program noise scale p", "stage5_accuracy_drr40.png", models=["DRR-40%"])
        fig_diff(data, "p", 0.0, "Program noise scale p   (noise = [p, 0, 0])", "stage5_diff_vs_naive.png",
                 ylim=(-7, 8.5), symbol="p", d=0.0, compare_d=1.0)
    print("\nsaved to", OUT)


if __name__ == "__main__":
    main()
