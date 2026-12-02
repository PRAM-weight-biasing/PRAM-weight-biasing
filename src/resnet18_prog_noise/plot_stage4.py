"""Figures for stage 4 (DRR ratio x mapping on every noise condition), from results/raw/*.csv. PNG only.

    cd src && python -m resnet18_prog_noise.plot_stage4                 # 1 month
    cd src && python -m resnet18_prog_noise.plot_stage4 --time "1 year"

  stage4_accuracy_<time>.png   accuracy vs noise level; line = DRR ratio, column = mapping,
                               row = split (A [p, 0, 1], B [p, 1, 1], R [0, r, 1])
  stage4_drr_gain_<time>.png   same layout; y = accuracy - Original with the same mapping (paired over seeds),
                               band = +/- 2 SEM. A gain that grows with the noise level = DRR acts on that noise.
  stage4_map_<time>.png        accuracy for every (mapping, DRR ratio) at six noise conditions; the best cell is framed
Prints the best (mapping, DRR ratio) per condition and the DRR gain table.
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

INK, INK_MUTED, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#52514e"
DRR_COLOR = {20: "#86b6ef", 40: "#3987e5", 60: "#1c5cab", 80: "#0d366b"}      # one hue, light -> dark (ordinal)
DRR_MARKER = {20: "o", 40: "s", 60: "^", 80: "D"}
BLUES = LinearSegmentedColormap.from_list("blue_ramp", ["#eef5fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
MODEL_RATIO = {"vanilla-Resnet18": 0, "Resnet18_p0.2": 20, "Resnet18_p0.4": 40, "Resnet18_p0.6": 60, "Resnet18_p0.8": 80}
MAPPINGS = ["naive", "pDCM33", "pDCM66", "DCM"]
MAPPING_LABEL = {"naive": "Naive + GDC", "pDCM33": "pDCM 33%", "pDCM66": "pDCM 66%", "DCM": "DCM"}
DISTORTION = {"0.0": "DCM", "0.3": "pDCM66", "0.7": "pDCM33"}
TIMES = {"1 day": 86400.0, "1 month": 2592000.0, "1 year": 31104000.0}
# (row label, swept axis, fixed value of the other scale, x label)
SPLITS = [("[p, 0, 1]", "p", 0.0, "Program noise scale p"), ("[p, 1, 1]", "p", 1.0, "Program noise scale p"),
          ("[0, r, 1]", "r", 0.0, "Read noise scale r")]
MAP_CONDITIONS = [(0, 0), (0.5, 0), (1, 0), (1.5, 0), (0, 1), (1, 1)]            # (p, r), drift scale 1
N_REP = 10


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
    data = data[(data.d == 1) & (data.rep < N_REP) & data.model.isin(MODEL_RATIO)].copy()
    data["drr"] = data.model.map(MODEL_RATIO)
    n = data.groupby(["p", "r", "drr", "mapping"]).rep.nunique()
    print(f"cells (condition x model x mapping): {len(n)}, reps per cell: {sorted(n.unique())}")
    return data


def clean(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def split_rows(data, axis, fixed, t):
    other = "r" if axis == "p" else "p"
    return data[(data[other] == fixed) & (data["Time (s)"] == t)]


def model_legend(fig, with_original):
    handles = []
    if with_original:
        handles.append(Line2D([], [], color=GRAY, linestyle="--", marker="x", markersize=5.5, linewidth=1.6, label="Original"))
    handles += [Line2D([], [], color=DRR_COLOR[k], marker=DRR_MARKER[k], markersize=5, linewidth=1.7,
                       markeredgecolor="white", label=f"DRR-{k}%") for k in DRR_COLOR]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 1.0))


def grid_figure(data, t_label, fname, gain):
    t = TIMES[t_label]
    fig, axes = plt.subplots(len(SPLITS), len(MAPPINGS), figsize=(11.6, 8.6), sharey="row", squeeze=False)
    for i, (row_label, axis, fixed, xlabel) in enumerate(SPLITS):
        s = split_rows(data, axis, fixed, t)
        levels = sorted(s[axis].unique())
        for j, mapping in enumerate(MAPPINGS):
            ax = axes[i][j]
            wide = s[s.mapping == mapping].pivot_table(index=[axis, "rep"], columns="drr", values="Accuracy")
            if gain:
                ax.axhline(0, color=INK, linewidth=1.0)
                for k in DRR_COLOR:
                    g = (wide[k] - wide[0]).groupby(level=0)
                    mean, sem = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
                    ax.fill_between(mean.index, mean - 2 * sem, mean + 2 * sem, color=DRR_COLOR[k], alpha=0.10, linewidth=0)
                    ax.plot(mean.index, mean, color=DRR_COLOR[k], marker=DRR_MARKER[k], markersize=5, linewidth=1.7,
                            markeredgecolor="white", markeredgewidth=0.6)
            else:
                mean = wide.groupby(level=0).mean()
                ax.plot(mean.index, mean[0], color=GRAY, linestyle="--", marker="x", markersize=5.5, linewidth=1.6,
                        markeredgewidth=1.3)
                for k in DRR_COLOR:
                    ax.plot(mean.index, mean[k], color=DRR_COLOR[k], marker=DRR_MARKER[k], markersize=5, linewidth=1.7,
                            markeredgecolor="white", markeredgewidth=0.6)
            if i == 0:
                ax.set_title(MAPPING_LABEL[mapping], fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{row_label}\n" + ("Accuracy − Original (%p)" if gain else "Accuracy (%)"))
            ax.set_xlabel(xlabel)
            ax.set_xticks(levels)
            ax.set_xticklabels([f"{v:g}" for v in levels])
            ax.set_xlim(min(levels) - 0.06, max(levels) + 0.06)
            clean(ax)
    model_legend(fig, with_original=not gain)
    fig.text(0.012, 1 - 0.16 / fig.get_figheight(), f"After {t_label}", fontsize=12, fontweight="bold", color=INK, va="center")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)


def map_figure(data, t_label, fname):
    t = TIMES[t_label]
    sub = data[data["Time (s)"] == t]
    tables = {}
    for p, r in MAP_CONDITIONS:
        s = sub[(sub.p == p) & (sub.r == r)]
        tables[(p, r)] = s.pivot_table(index="mapping", columns="drr", values="Accuracy").reindex(MAPPINGS[::-1])
    vmin = np.floor(min(tb.values.min() for tb in tables.values()))
    vmax = np.ceil(max(tb.values.max() for tb in tables.values()))
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.6))
    for ax, ((p, r), tb) in zip(axes.ravel(), tables.items()):
        im = ax.imshow(tb.values, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
        best = np.unravel_index(np.argmax(tb.values), tb.shape)
        for (y, x), v in np.ndenumerate(tb.values):
            dark = (v - vmin) / (vmax - vmin) > 0.55
            ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK,
                    fontweight="bold" if (y, x) == best else "normal")
        ax.add_patch(Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, edgecolor="#e34948", linewidth=2.2))
        ax.set_xticks(range(tb.shape[1]))
        ax.set_xticklabels(["Original"] + [f"{k}" for k in tb.columns[1:]])
        ax.set_yticks(range(tb.shape[0]))
        ax.set_yticklabels([MAPPING_LABEL[m] for m in tb.index])
        ax.set_xlabel("DRR pruning ratio (%)")
        ax.set_title(f"[prog, read, drift] = [{p:g}, {r:g}, 1]", fontsize=9.5, color=INK)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(f"Accuracy (%) after {t_label}; red frame = highest", fontsize=10.5, color=INK, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 0.93, 0.96))
    cax = fig.add_axes([0.945, 0.12, 0.012, 0.74])
    fig.colorbar(im, cax=cax).outline.set_visible(False)
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)


def report(data, t_label):
    t = TIMES[t_label]
    sub = data[data["Time (s)"] == t]
    mean = sub.groupby(["p", "r", "mapping", "drr"]).Accuracy.mean()
    print(f"\nbest (mapping, DRR ratio) per condition, after {t_label}:")
    for (p, r), g in mean.groupby(level=["p", "r"]):
        top = g.sort_values(ascending=False).head(3)
        print(f"  [{p:g}, {r:g}, 1]: " + " | ".join(f"{m} + {'Original' if k == 0 else f'DRR-{k}%'} {v:.2f}"
                                                      for (_, _, m, k), v in top.items()))
    print(f"\nDRR gain (accuracy - Original, same mapping), after {t_label}, mean over seeds:")
    wide = sub.pivot_table(index=["p", "r", "mapping", "rep"], columns="drr", values="Accuracy")
    gain = wide[[20, 40, 60, 80]].sub(wide[0], axis=0).groupby(level=["mapping", "r", "p"]).mean().round(2)
    print(gain.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", choices=list(TIMES), default="1 month")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    data = load()
    tag = args.time.replace(" ", "")
    grid_figure(data, args.time, f"stage4_accuracy_{tag}.png", gain=False)
    grid_figure(data, args.time, f"stage4_drr_gain_{tag}.png", gain=True)
    map_figure(data, args.time, f"stage4_map_{tag}.png")
    report(data, args.time)
    print("\nsaved to", OUT)


if __name__ == "__main__":
    main()
