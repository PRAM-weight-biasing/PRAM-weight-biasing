"""Figures for stage 2 (stuck-cell percentage split), from results/raw/*.csv. PNG only.

    cd src && python -m resnet18_stuck_fault.plot_stage2

  stage2_accuracy_{original,drr20,drr40,drr60}.png
        accuracy vs stuck-cell percentage for one model; rows = noise [0, 0, 0] / [1, 1, 1],
        columns = SA-high at 1 s / 1 year, SA-low at 1 s / 1 year; color / marker = mapping.
  stage2_accuracy_by_drr_{naive,pDCM33,pDCM66,DCM}.png
        accuracy vs stuck-cell percentage for one mapping; same panels as stage2_accuracy_*; color = DRR ratio.
  stage2_1year_mapping_x_drr.png
        1 year only; rows = model (Original, DRR-20/40/60%), columns = SA-high / SA-low x noise;
        color / marker = mapping.
  stage2_drr_noise000.png, stage2_drr_noise111.png
        (DRR model - Original) of the same mapping, paired over seeds; rows = SA-high at 1 s / 1 year,
        SA-low at 1 s / 1 year; columns = mapping; color = DRR ratio.
  stage2_diff_vs_naive_{original,drr20,drr40,drr60}.png
        (mapping - Naive + GDC) of the same model, paired over seeds; panels as in stage2_accuracy_*.
  stage2_best_noise000.png, stage2_best_noise111.png
        mean accuracy of every mapping x model at f = 0 and three levels; rows = SA-high at 1 s / 1 year,
        SA-low at 1 s / 1 year; red frame = highest cell of the panel.
  stage2_loss_vs_time.png
        fault loss = accuracy(f = 0, t) - accuracy(f, t) of the same method and seed, noise [0, 0, 0],
        Original; rows = SA-high / SA-low, columns = three levels; color / marker = mapping.

Only (noise, mapping, model, fault, level) groups with all MIN_REP repetitions are drawn, so the script can be
run while stage 2 is still running. Line = mean over repetitions, band = +/- 1 std (accuracy) or +/- 2 SEM
(paired differences). The f = 0 point is drawn at the left end of the log axis (tick label "0").
Prints f* (the stuck-cell percentage where the mean accuracy is 1 %p below f = 0 of the same method;
log-f interpolation between the two adjacent levels) and writes it to results/stage2_fstar.csv.
"""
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

GRAY, BLUE, GREEN, YELLOW = "#52514e", "#2a78d6", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAPPINGS = ["naive", "pDCM33", "pDCM66", "DCM"]
MAPPING_STYLE = {"naive": (GRAY, "x"), "pDCM33": (BLUE, "o"), "pDCM66": (YELLOW, "s"), "DCM": (GREEN, "^")}
MAPPING_LABEL = {"naive": "Naive + GDC", "pDCM33": "pDCM 33%", "pDCM66": "pDCM 66%", "DCM": "DCM"}
DISTORTION = {"0.0": "DCM", "0.3": "pDCM66", "0.7": "pDCM33"}
MODELS = {"original": "vanilla-Resnet18", "drr20": "Resnet18_p0.2", "drr40": "Resnet18_p0.4", "drr60": "Resnet18_p0.6"}
MODEL_LABEL = {"original": "Original", "drr20": "DRR-20%", "drr40": "DRR-40%", "drr60": "DRR-60%"}
SW = {"original": 93.07, "drr20": 92.46, "drr40": 92.81, "drr60": 92.55}     # S/W accuracy printed by the runs
DRR_COLOR = {"drr20": "#86b6ef", "drr40": "#3987e5", "drr60": "#1c5cab"}     # one hue, light -> dark (ordinal)
DRR_MARKER = {"drr20": "o", "drr40": "s", "drr60": "^"}
MODEL_STYLE = {"original": (GRAY, "x"), **{m: (DRR_COLOR[m], DRR_MARKER[m]) for m in DRR_COLOR}}
BLUES = LinearSegmentedColormap.from_list("blue_ramp", ["#eef5fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
RED = "#e34948"
NOISES = ["0, 0, 0", "1, 1, 1"]
FAULTS = {"high": "SA-high", "low": "SA-low"}
TIMES = {"1 s": 1.0, "1 day": 86400.0, "1 month": 2592000.0, "1 year": 31104000.0}
LOSS_LEVELS = {"high": [0.1, 0.3, 1.0], "low": [1.0, 3.0, 10.0]}
MIN_REP = 10


def load():
    """Long table (noise, mapping, model, fault, f, rep, Time (s), Accuracy) of the complete groups."""
    frames = []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "raw", "results_*.csv"))):
        base = os.path.basename(path)
        m = re.match(r"results_(\w+?)_gdc.*noise-\[(.*?)\].*_distortion-([\d.]+)_.*_fault-(\w+)-([\d.]+)\.csv", base)
        mapping = "naive" if m.group(1) == "naive" else DISTORTION[m.group(3)]
        raw = pd.read_csv(path, float_precision="round_trip")
        raw["noise"], raw["mapping"], raw["fault"], raw["f"] = m.group(2), mapping, m.group(4), float(m.group(5))
        for model, name in MODELS.items():
            sel = raw[raw["model"] == name]
            if sel["rep"].nunique() >= MIN_REP:
                frames.append(sel[sel["rep"] < MIN_REP].assign(model=model))
    return pd.concat(frames, ignore_index=True)


def curve(data, noise, mapping, model, fault, t):
    """Per-seed accuracy table: index = rep, columns = f (0 first). None if f = 0 or every level is missing."""
    sel = data[(data["noise"] == noise) & (data["mapping"] == mapping) & (data["model"] == model)
               & (data["Time (s)"] == t) & (data["fault"].isin([fault, "none"]))]
    table = sel.pivot_table(index="rep", columns="f", values="Accuracy")
    if 0.0 not in table.columns or table.shape[1] < 2:
        return None
    return table.sort_index(axis=1)


def x_positions(levels):
    """x for [0] + levels on a log axis: f = 0 sits half a decade left of the lowest level."""
    return np.r_[levels[0] / 10 ** 0.5, levels]


def style_axis(ax, levels):
    ax.set_xscale("log")
    ax.set_xticks(x_positions(levels))
    ax.set_xticklabels(["0"] + [f"{v:g}" for v in levels])
    ax.minorticks_off()
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def all_levels(data, fault):
    return sorted(data.loc[data["fault"] == fault, "f"].unique())


# ----------------------------------------------------------------------------------------------------------
def plot_accuracy(data, model):
    panels = [("high", "1 s"), ("high", "1 year"), ("low", "1 s"), ("low", "1 year")]
    fig, axes = plt.subplots(len(NOISES), len(panels), figsize=(15, 6.6), sharey=True)
    drawn = set()
    for row, noise in enumerate(NOISES):
        for col, (fault, t_label) in enumerate(panels):
            ax, levels = axes[row, col], all_levels(data, fault)
            for mapping in MAPPINGS:
                table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                if table is None:
                    continue
                color, marker = MAPPING_STYLE[mapping]
                x = x_positions(levels)[[0] + [levels.index(f) + 1 for f in table.columns[1:]]]
                mean, std = table.mean().to_numpy(), table.std(ddof=1).to_numpy()
                ax.plot(x, mean, color=color, marker=marker, markersize=6, linewidth=2, markeredgewidth=1.5)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
                drawn.add(mapping)
            ax.axhline(SW[model], color=INK_MUTED, linewidth=0.8, linestyle=":")
            style_axis(ax, levels)
            ax.set_ylim(0, 100)
            if row == 0:
                ax.set_title(f"{FAULTS[fault]}, {t_label}", color=INK, fontsize=11)
            if row == len(NOISES) - 1:
                ax.set_xlabel("Stuck cells (%)", color=INK)
            if col == 0:
                ax.set_ylabel(f"noise [{noise}]\nAccuracy (%)", color=INK)
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], markersize=6, linewidth=2,
                      label=MAPPING_LABEL[m]) for m in MAPPINGS if m in drawn]
    handles.append(Line2D([], [], color=INK_MUTED, linewidth=0.8, linestyle=":", label=f"S/W {SW[model]:.2f}%"))
    axes[0, 0].legend(handles=handles, loc="lower left", frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL_LABEL[model]}: accuracy vs stuck-cell percentage (mean ± 1 std, {MIN_REP} repetitions)",
                 color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, f"stage2_accuracy_{model}.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_accuracy_by_drr(data, mapping):
    panels = [("high", "1 s"), ("high", "1 year"), ("low", "1 s"), ("low", "1 year")]
    fig, axes = plt.subplots(len(NOISES), len(panels), figsize=(15, 6.6), sharey=True)
    for row, noise in enumerate(NOISES):
        for col, (fault, t_label) in enumerate(panels):
            ax, levels = axes[row, col], all_levels(data, fault)
            for model, (color, marker) in MODEL_STYLE.items():
                table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                if table is None:
                    continue
                x = x_positions(levels)[[0] + [levels.index(f) + 1 for f in table.columns[1:]]]
                mean, std = table.mean().to_numpy(), table.std(ddof=1).to_numpy()
                ax.plot(x, mean, color=color, marker=marker, markersize=6, linewidth=2, markeredgewidth=1.5)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
            style_axis(ax, levels)
            ax.set_ylim(0, 100)
            if row == 0:
                ax.set_title(f"{FAULTS[fault]}, {t_label}", color=INK, fontsize=11)
            if row == len(NOISES) - 1:
                ax.set_xlabel("Stuck cells (%)", color=INK)
            if col == 0:
                ax.set_ylabel(f"noise [{noise}]\nAccuracy (%)", color=INK)
    handles = [Line2D([], [], color=c, marker=m, markersize=6, linewidth=2, label=MODEL_LABEL[k])
               for k, (c, m) in MODEL_STYLE.items()]
    axes[0, 0].legend(handles=handles, loc="lower left", frameon=False, fontsize=9)
    fig.suptitle(f"{MAPPING_LABEL[mapping]}: accuracy vs stuck-cell percentage by DRR ratio "
                 f"(mean ± 1 std, {MIN_REP} repetitions)", color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, f"stage2_accuracy_by_drr_{mapping}.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_1year(data, t_label="1 year"):
    cols = [("high", "0, 0, 0"), ("high", "1, 1, 1"), ("low", "0, 0, 0"), ("low", "1, 1, 1")]
    models = list(MODELS)
    fig, axes = plt.subplots(len(models), len(cols), figsize=(15, 12.5), sharey=True)
    for row, model in enumerate(models):
        for col, (fault, noise) in enumerate(cols):
            ax, levels = axes[row, col], all_levels(data, fault)
            for mapping in MAPPINGS:
                table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                if table is None:
                    continue
                color, marker = MAPPING_STYLE[mapping]
                x = x_positions(levels)[[0] + [levels.index(f) + 1 for f in table.columns[1:]]]
                mean, std = table.mean().to_numpy(), table.std(ddof=1).to_numpy()
                ax.plot(x, mean, color=color, marker=marker, markersize=6, linewidth=2, markeredgewidth=1.5)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
            style_axis(ax, levels)
            ax.set_ylim(0, 100)
            if row == 0:
                ax.set_title(f"{FAULTS[fault]}, noise [{noise}]", color=INK, fontsize=11)
            if row == len(models) - 1:
                ax.set_xlabel("Stuck cells (%)", color=INK)
            if col == 0:
                ax.set_ylabel(f"{MODEL_LABEL[model]}\nAccuracy (%)", color=INK)
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], markersize=6, linewidth=2,
                      label=MAPPING_LABEL[m]) for m in MAPPINGS]
    axes[0, 0].legend(handles=handles, loc="lower left", frameon=False, fontsize=9)
    fig.suptitle(f"Mapping × DRR ratio at {t_label}: accuracy vs stuck-cell percentage "
                 f"(mean ± 1 std, {MIN_REP} repetitions)", color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, "stage2_1year_mapping_x_drr.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_drr(data, noise):
    rows = [("high", "1 s"), ("high", "1 year"), ("low", "1 s"), ("low", "1 year")]
    mappings = [m for m in MAPPINGS if curve(data, noise, m, "original", "high", 1.0) is not None]
    fig, axes = plt.subplots(len(rows), len(mappings), figsize=(4.4 * len(mappings), 11), sharey="row", squeeze=False)
    drawn = set()
    for r, (fault, t_label) in enumerate(rows):
        levels = all_levels(data, fault)
        for c, mapping in enumerate(mappings):
            ax = axes[r, c]
            base = curve(data, noise, mapping, "original", fault, TIMES[t_label])
            for model in DRR_COLOR:
                table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                if table is None or base is None:
                    continue
                common = [f for f in table.columns if f in base.columns]
                diff = table[common] - base[common]                      # same seed = same fault positions
                x = x_positions(levels)[[0] + [levels.index(f) + 1 for f in common[1:]]]
                mean = diff.mean().to_numpy()
                sem2 = 2 * diff.std(ddof=1).to_numpy() / np.sqrt(len(diff))
                ax.plot(x, mean, color=DRR_COLOR[model], marker=DRR_MARKER[model], markersize=6, linewidth=2)
                ax.fill_between(x, mean - sem2, mean + sem2, color=DRR_COLOR[model], alpha=0.18, linewidth=0)
                drawn.add(model)
            ax.axhline(0, color=INK, linewidth=0.9)
            style_axis(ax, levels)
            if r == 0:
                ax.set_title(MAPPING_LABEL[mapping], color=INK, fontsize=11)
            if r == len(rows) - 1:
                ax.set_xlabel("Stuck cells (%)", color=INK)
            if c == 0:
                ax.set_ylabel(f"{FAULTS[fault]}, {t_label}\nDRR − Original (%p)", color=INK)
    handles = [Line2D([], [], color=DRR_COLOR[m], marker=DRR_MARKER[m], markersize=6, linewidth=2,
                      label=MODEL_LABEL[m]) for m in DRR_COLOR if m in drawn]
    axes[0, 0].legend(handles=handles, loc="best", frameon=False, fontsize=9)
    fig.suptitle(f"Accuracy difference to the Original model of the same mapping, noise [{noise}] "
                 f"(paired over seeds, band = ± 2 SEM)", color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, f"stage2_drr_noise{noise.replace(', ', '')}.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_diff_vs_naive(data, model):
    panels = [("high", "1 s"), ("high", "1 year"), ("low", "1 s"), ("low", "1 year")]
    fig, axes = plt.subplots(len(NOISES), len(panels), figsize=(15, 6.6), sharey=True)
    for row, noise in enumerate(NOISES):
        for col, (fault, t_label) in enumerate(panels):
            ax, levels = axes[row, col], all_levels(data, fault)
            base = curve(data, noise, "naive", model, fault, TIMES[t_label])
            for mapping in MAPPINGS[1:]:
                table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                if table is None or base is None:
                    continue
                color, marker = MAPPING_STYLE[mapping]
                diff = table - base                                       # same seed = same fault positions
                mean = diff.mean().to_numpy()
                sem2 = 2 * diff.std(ddof=1).to_numpy() / np.sqrt(len(diff))
                x = x_positions(levels)
                ax.plot(x, mean, color=color, marker=marker, markersize=6, linewidth=2)
                ax.fill_between(x, mean - sem2, mean + sem2, color=color, alpha=0.15, linewidth=0)
            ax.axhline(0, color=INK, linewidth=0.9)
            style_axis(ax, levels)
            if row == 0:
                ax.set_title(f"{FAULTS[fault]}, {t_label}", color=INK, fontsize=11)
            if row == len(NOISES) - 1:
                ax.set_xlabel("Stuck cells (%)", color=INK)
            if col == 0:
                ax.set_ylabel(f"noise [{noise}]\nMapping − Naive + GDC (%p)", color=INK)
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], markersize=6, linewidth=2,
                      label=MAPPING_LABEL[m]) for m in MAPPINGS[1:]]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL_LABEL[model]}: accuracy difference to Naive + GDC (paired over seeds, band = ± 2 SEM)",
                 color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, f"stage2_diff_vs_naive_{model}.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_best(data, noise):
    rows = [("high", "1 s"), ("high", "1 year"), ("low", "1 s"), ("low", "1 year")]
    models = list(MODELS)
    fig, axes = plt.subplots(len(rows), 4, figsize=(13.5, 11.5))
    for r, (fault, t_label) in enumerate(rows):
        for c, f in enumerate([0.0] + LOSS_LEVELS[fault]):
            ax = axes[r, c]
            grid = np.full((len(MAPPINGS), len(models)), np.nan)
            for i, mapping in enumerate(MAPPINGS):
                for j, model in enumerate(models):
                    table = curve(data, noise, mapping, model, fault, TIMES[t_label])
                    if table is not None and f in table.columns:
                        grid[i, j] = table[f].mean()
            ax.imshow(grid, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
            for i in range(len(MAPPINGS)):
                for j in range(len(models)):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=9,
                                color="white" if grid[i, j] > 55 else INK)
            if not np.all(np.isnan(grid)):
                bi, bj = np.unravel_index(np.nanargmax(grid), grid.shape)
                ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=RED, linewidth=2.2))
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([MODEL_LABEL[m].replace("DRR-", "DRR\n") for m in models], fontsize=8)
            ax.set_yticks(range(len(MAPPINGS)))
            ax.set_yticklabels([MAPPING_LABEL[m] for m in MAPPINGS] if c == 0 else [], fontsize=9)
            ax.tick_params(length=0, colors=INK_MUTED)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_title(f"{FAULTS[fault]} {f:g}%, {t_label}" if f else f"no fault, {t_label}", color=INK, fontsize=10)
    fig.suptitle(f"Mean accuracy (%) of mapping × model, noise [{noise}] (red frame = highest of the panel)",
                 color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, f"stage2_best_noise{noise.replace(', ', '')}.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


def plot_loss_vs_time(data, noise="0, 0, 0", model="original"):
    times = list(TIMES.items())
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))      # own y scale: the loss differs by 10x between levels
    drawn = set()
    for r, fault in enumerate(FAULTS):
        for c, f in enumerate(LOSS_LEVELS[fault]):
            ax = axes[r, c]
            for mapping in MAPPINGS:
                mean, sem2 = [], []
                for _, t in times:
                    table = curve(data, noise, mapping, model, fault, t)
                    if table is None or f not in table.columns:
                        break
                    loss = table[0.0] - table[f]
                    mean.append(loss.mean())
                    sem2.append(2 * loss.std(ddof=1) / np.sqrt(len(loss)))
                if len(mean) < len(times):
                    continue
                mean, sem2, x = np.array(mean), np.array(sem2), np.arange(len(times))
                color, marker = MAPPING_STYLE[mapping]
                ax.plot(x, mean, color=color, marker=marker, markersize=6, linewidth=2, markeredgewidth=1.5)
                ax.fill_between(x, mean - sem2, mean + sem2, color=color, alpha=0.15, linewidth=0)
                drawn.add(mapping)
            ax.set_xticks(np.arange(len(times)))
            ax.set_xticklabels([label for label, _ in times])
            ax.set_ylim(bottom=0)
            ax.grid(color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK_MUTED, labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"{FAULTS[fault]} {f:g}%", color=INK, fontsize=11)
            if c == 0:
                ax.set_ylabel("Fault loss (%p)", color=INK)
            if r == 1:
                ax.set_xlabel("Time after programming", color=INK)
    handles = [Line2D([], [], color=MAPPING_STYLE[m][0], marker=MAPPING_STYLE[m][1], markersize=6, linewidth=2,
                      label=MAPPING_LABEL[m]) for m in MAPPINGS if m in drawn]
    axes[0, 0].legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL_LABEL[model]}, noise [{noise}]: accuracy(f = 0, t) − accuracy(f, t) "
                 f"(paired over seeds, band = ± 2 SEM)", color=INK, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT, "stage2_loss_vs_time.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out)


# ----------------------------------------------------------------------------------------------------------
def f_star(table, drop=1.0):
    """Stuck-cell percentage where the mean accuracy is `drop` %p below f = 0 (log-f interpolation)."""
    mean = table.mean()
    levels, loss = list(mean.index[1:]), (mean.iloc[0] - mean.iloc[1:]).to_numpy()
    if loss[0] >= drop:
        return f"<{levels[0]:g}"
    for i in range(1, len(levels)):
        if loss[i] >= drop:
            frac = (drop - loss[i - 1]) / (loss[i] - loss[i - 1])
            return f"{10 ** (np.log10(levels[i - 1]) + frac * np.log10(levels[i] / levels[i - 1])):.2g}"
    return f">{levels[-1]:g}"


def fstar_table(data):
    rows = []
    for noise in NOISES:
        for model in MODELS:
            for mapping in MAPPINGS:
                for fault in FAULTS:
                    row = {"noise": f"[{noise}]", "model": MODEL_LABEL[model], "mapping": MAPPING_LABEL[mapping],
                           "fault": FAULTS[fault]}
                    for t_label, t in TIMES.items():
                        table = curve(data, noise, mapping, model, fault, t)
                        if table is None or table.shape[1] < 7:          # all 6 levels needed
                            break
                        row[t_label] = f_star(table)
                    else:
                        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(HERE, "results", "stage2_fstar.csv"), index=False)
    print("\nf* (%): stuck-cell percentage with a 1 %p loss against f = 0 of the same method")
    print(table.to_string(index=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load()
    groups = data.groupby(["noise", "mapping", "model", "fault", "f"]).ngroups
    print(f"complete groups ({MIN_REP} reps): {groups}")
    for model in MODELS:
        plot_accuracy(data, model)
        plot_diff_vs_naive(data, model)
    for mapping in MAPPINGS:
        plot_accuracy_by_drr(data, mapping)
    plot_1year(data)
    for noise in NOISES:
        plot_drr(data, noise)
        plot_best(data, noise)
    plot_loss_vs_time(data)
    fstar_table(data)


if __name__ == "__main__":
    main()
