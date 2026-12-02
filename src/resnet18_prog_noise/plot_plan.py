"""Figures for PLAN.md (existing data, split design, pilot, pre-calculation). PNG only.

    cd src && python -m resnet18_prog_noise.plot_plan

Sources
  existing data  : z_data_processing/test_results_v4.xlsx (ResNet-18, ideal IO, GDC on, 30 reps; the data of Fig. S7)
  pilot          : results/pilot_A_3rep.csv
  weight error   : results/precalc_weight_error.csv
  sigma_prog(G)  : polynomial in src/module/noise_pcm.py (prog_coeff, reference g_max 25 uS)
Labels follow the final paper figure results/final_paper/figS_pgm_noise.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "figures")

# same colors / markers as src/densenet121/plot_stages.py
GRAY, BLUE, RED, GREEN, YELLOW = "#52514e", "#2a78d6", "#e34948", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MAPPING_STYLE = {"naive": (GRAY, "x", "--"), "pDCM33": (BLUE, "o", "-"), "pDCM66": (YELLOW, "s", "-"),
                 "DCM": (GREEN, "^", "-")}
MAPPING_LABEL = {"naive": "Naive + GDC", "pDCM33": "pDCM 33%", "pDCM66": "pDCM 66%", "DCM": "DCM"}
MAPPINGS = list(MAPPING_STYLE)
SW_STYLE = dict(color=INK, linewidth=1.0, linestyle=(0, (5, 3)))
TIME_RAMP = {"1 day": "#86b6ef", "1 month": "#3987e5", "1 year": "#1c5cab"}      # one hue, light -> dark
TIMES = {"1 day": 86400, "1 month": 2592000, "1 year": 31104000}
G_MAX, G_MIN = 25.0, 0.1


def sigma_prog(g):
    x = np.asarray(g) / G_MAX
    return 0.26348 + 1.9650 * x - 1.1731 * x ** 2


def g_zero_weight(mapping):
    """Conductance of both devices for weight 0 (1-month DCM profile: coeff_c = 10.02 uS)."""
    return {"naive": G_MIN, "pDCM33": 10.02103784 / 3, "pDCM66": 10.02103784 * 2 / 3, "DCM": 10.02103784}[mapping]


def clean(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def line(ax, x, y, mapping, std=None, **kw):
    color, marker, ls = MAPPING_STYLE[mapping]
    if std is not None:
        ax.fill_between(x, np.asarray(y) - std, np.asarray(y) + std, color=color, alpha=0.14, linewidth=0)
    edge_only = marker == "x"
    return ax.plot(x, y, color=color, marker=marker, markersize=5.5, linewidth=1.8, linestyle=ls,
                   markerfacecolor=color, markeredgecolor=color if edge_only else "white",
                   markeredgewidth=1.3 if edge_only else 0.7, **kw)[0]


def end_labels(ax, x, items, min_gap, dx=6, fontsize=8):
    """Direct labels right of the last point; items = [(y, text)], pushed apart to at least min_gap (data units)."""
    items = sorted(items)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = (sum(y for y, _ in items) - sum(ys)) / len(ys)          # keep the group centred on the data
    for (y0, text), y in zip(items, ys):
        ax.annotate(text, (x, y + shift), xytext=(dx, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=fontsize, color=INK)


def mapping_legend(fig, mappings, **kw):
    handles = []
    for m in mappings:
        color, marker, ls = MAPPING_STYLE[m]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5.5,
                              markeredgecolor=color if marker == "x" else "white", label=MAPPING_LABEL[m]))
    return fig.legend(handles=handles, frameon=False, fontsize=8.5, **kw)


# ----------------------------------------------------------------------------------------------
def load_existing():
    df = pd.read_excel(os.path.join(ROOT, "z_data_processing", "test_results_v4.xlsx"), engine="openpyxl")
    df = df.loc[:, ~df.columns.str.contains("Unnamed:")]
    d = df[(df.GDC == "on") & (df.IOparameter == "ideal") & (df.AdaBS == "-") & (df.n_rep == 30)].copy()
    d = d[d.drift_noise_scale.isin([0, 1])]
    # naive rows exist with GDC and with the fixed alpha (0.024); the paper's "Naive + GDC" is the GDC one
    d = d[~((d.mapping == "naive") & (d["alpha"].astype(str) != "GDC"))]
    d = d[((d.model_type == "vanilla")) | ((d.model_type == "0.4_retrained") & (d.FT_lr == 0.0001))]
    d["noise"] = list(zip(d.pgm_noise_scale.astype(int), d.read_noise_scale.astype(int), d.drift_noise_scale.astype(int)))
    return d


def fig_existing(d):
    """Section 2: 1-month accuracy under the four cumulative noise conditions of Fig. S7."""
    steps = [((0, 0, 0), "drift only"), ((0, 0, 1), "+ drift coeff.\nvariation"), ((0, 1, 1), "+ read\nnoise"),
             ((1, 1, 1), "+ program\nnoise")]
    models = [("vanilla", "Original", 93.07), ("0.4_retrained", "DRR-40%", 92.81)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    x = np.arange(len(steps))
    for ax, (model, title, sw) in zip(axes, models):
        sub = d[(d.model_type == model) & (d.inf_time == TIMES["1 month"])]
        ends = []
        for m in MAPPINGS:
            s = sub[sub.mapping == m].set_index("noise")
            y = np.array([s.loc[[n], "accuracy"].iloc[0] for n, _ in steps], dtype=float)
            sd = np.array([s.loc[[n], "std"].iloc[0] for n, _ in steps], dtype=float)
            line(ax, x, y, m, std=sd)
            ends.append((y[-1], f"{y[-1]:.1f}"))
        end_labels(ax, x[-1], ends, min_gap=1.0)
        ax.axhline(sw, zorder=1.5, **SW_STYLE)
        ax.annotate("Baseline (S/W)", (x[0] - 0.25, sw), xytext=(0, 3), textcoords="offset points", fontsize=7.5,
                    color=INK_MUTED, va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in steps], fontsize=8)
        ax.set_xlim(-0.3, len(steps) - 0.45)
        ax.set_title(title, fontsize=10, color=INK)
        clean(ax)
    axes[0].set_ylabel("Accuracy at 1 month (%)")
    axes[0].set_ylim(73, 95)
    mapping_legend(fig, MAPPINGS, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "plan_existing_data.png"), dpi=200)
    plt.close(fig)


def fig_sigma():
    """Section 3.1: sigma_prog(G) at p = 1 and where each mapping puts a zero weight."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    g = np.linspace(0, G_MAX, 400)
    ax.plot(g, sigma_prog(g), color=INK_MUTED, linewidth=1.8)
    offsets = {"naive": (8, -12), "pDCM33": (8, -10), "pDCM66": (8, -10), "DCM": (8, -10)}
    for m in MAPPINGS:
        color, marker, _ = MAPPING_STYLE[m]
        g0 = g_zero_weight(m)
        s0 = float(sigma_prog(g0))
        ax.plot([g0], [s0], linestyle="none", marker="o", markersize=8, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        ax.annotate(f"{MAPPING_LABEL[m].replace(' + GDC', '')}: G = {g0:.1f} µS\nσ = {s0:.2f} µS ({100 * s0 / G_MAX:.1f}% of G$_{{max}}$)",
                    (g0, s0), xytext=offsets[m], textcoords="offset points", fontsize=7.8, color=INK, va="top")
    g_pk = 1.9650 / (2 * 1.1731) * G_MAX
    ax.annotate(f"max {float(sigma_prog(g_pk)):.2f} µS ({100 * float(sigma_prog(g_pk)) / G_MAX:.1f}%)", (g_pk, float(sigma_prog(g_pk))),
                xytext=(0, 6), textcoords="offset points", fontsize=7.8, color=INK_MUTED, ha="center")
    ax.set_xlabel("Target conductance G (µS)")
    ax.set_ylabel("σ$_{prog}$ at p = 1 (µS)")
    ax.set_xlim(-0.8, 25.5)
    ax.set_ylim(0, 1.25)
    ax.set_title("Programming noise vs conductance; markers = both devices of a zero weight", fontsize=8.5, color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plan_sigma_prog.png"), dpi=200)
    plt.close(fig)


def fig_design():
    """Section 3.2: conditions in the (program noise, read noise) plane, drift coefficient variation = 1."""
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    conds = [
        ("A  [p, 0, 1]", BLUE, "o", [(p, 0) for p in (0.25, 0.5, 0.75, 1, 1.5)]),
        ("B  [p, 1, 1]", GREEN, "^", [(0.25, 1), (0.5, 1)]),
        ("R  [0, r, 1]", YELLOW, "s", [(0, r) for r in (0.25, 0.5, 0.75)]),
    ]
    for label, color, marker, pts in conds:
        ax.plot(*zip(*pts), linestyle="none", marker=marker, markersize=9, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=1.0, label=f"new: {label}", zorder=3)
    existing = [((0, 0), "S7: + drift coeff. variation", (8, 9), "left"), ((0, 1), "S7: + read noise", (8, 9), "left"),
                ((1, 1), "S7: + program noise", (0, 11), "center")]
    ax.plot(*zip(*[p for p, *_ in existing]), linestyle="none", marker="o", markersize=10, markerfacecolor="white",
            markeredgecolor=GRAY, markeredgewidth=1.8, label="existing (30 reps), re-run with the same 10 seeds", zorder=3)
    for (px, py), text, off, ha in existing:
        ax.annotate(text, (px, py), xytext=off, textcoords="offset points", fontsize=7.8, color=INK_MUTED, ha=ha)
    ax.set_xlabel("Program noise scale p")
    ax.set_ylabel("Read noise scale r")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.5])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", "1.5"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlim(-0.12, 1.62)
    ax.set_ylim(-0.15, 1.28)
    ax.set_title("Split design (drift coeff. variation = 1)", fontsize=9.5, color=INK)
    clean(ax)
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.45))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plan_split_design.png"), dpi=200)
    plt.close(fig)


def fig_pilot(d):
    """Section 3.4: pilot on condition A (3 reps); p = 0 is the existing 30-rep mean."""
    pilot = pd.read_csv(os.path.join(HERE, "results", "pilot_A_3rep.csv"))
    ex = d[(d.model_type == "vanilla") & (d.noise == (0, 0, 1))]

    def series(mapping, t):
        e = ex[(ex.mapping == mapping) & (ex.inf_time == t)].iloc[0]
        p = pilot[(pilot.mapping == mapping) & (pilot["Time (s)"] == t)].sort_values("prog")
        return (np.r_[0.0, p.prog.to_numpy()], np.r_[e.accuracy, p["Mean Accuracy"].to_numpy()],
                np.r_[e["std"], p["Std Accuracy"].to_numpy()])

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    ax = axes[0]
    ends = []
    for m in ("naive", "DCM"):
        x, y, sd = series(m, TIMES["1 month"])
        line(ax, x, y, m, std=sd, label=MAPPING_LABEL[m])
        ax.plot([0], [y[0]], linestyle="none", marker="o", markersize=7.5, markerfacecolor="white",
                markeredgecolor=MAPPING_STYLE[m][0], markeredgewidth=1.5, zorder=4)
        ends.append((y[-1], MAPPING_LABEL[m]))
    end_labels(ax, 1.0, ends, min_gap=0.5)
    ax.set_xlabel("Program noise scale p   (noise = [p, 0, 1])")
    ax.set_ylabel("Accuracy at 1 month (%)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(-0.06, 1.33)
    ax.set_title("Mean ± std over 3 reps (open marker: 30 reps)", fontsize=9, color=INK)
    clean(ax)

    ax = axes[1]
    ax.axhline(0, color=INK, linewidth=1.0)
    ends = []
    for label, t in TIMES.items():
        x, yn, _ = series("naive", t)
        _, yd, _ = series("DCM", t)
        diff = yd - yn
        c = TIME_RAMP[label]
        ax.plot(x, diff, color=c, marker="o", markersize=5.5, linewidth=1.8, markeredgecolor="white", markeredgewidth=0.7)
        ax.plot([0], [diff[0]], linestyle="none", marker="o", markersize=7.5, markerfacecolor="white",
                markeredgecolor=c, markeredgewidth=1.5, zorder=4)
        ends.append((diff[-1], f"after {label}"))
    end_labels(ax, 1.0, ends, min_gap=0.42)
    ax.annotate("DCM better", (0.02, 0.97), xycoords="axes fraction", fontsize=8, color=INK_MUTED, va="top")
    ax.annotate("Naive + GDC better", (0.02, 0.04), xycoords="axes fraction", fontsize=8, color=INK_MUTED, va="bottom")
    ax.set_xlabel("Program noise scale p   (noise = [p, 0, 1])")
    ax.set_ylabel("DCM − Naive + GDC (%p)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(-0.06, 1.36)
    ax.set_ylim(-2.2, 3.4)
    ax.set_title("Accuracy difference (sign change = crossover)", fontsize=9, color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plan_pilot.png"), dpi=200)
    plt.close(fig)


def fig_weight_error():
    """Section 5, stage 1 pre-calculation: relative weight error right after programming."""
    we = pd.read_csv(os.path.join(HERE, "results", "precalc_weight_error.csv"))
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    ends = []
    for m in MAPPINGS:
        s = we[we.mapping == m].sort_values("prog")
        x = np.r_[0.0, s.prog.to_numpy()]
        y = np.r_[0.0, s.rel_weight_error.to_numpy()]
        line(ax, x, y, m)
        ends.append((y[-1], f"{MAPPING_LABEL[m].replace(' + GDC', '')}  {y[-1]:.2f}"))     # no GDC at t = 0
    end_labels(ax, 1.5, ends, min_gap=0.04)
    ax.set_xlabel("Program noise scale p")
    ax.set_ylabel("Relative weight error  ‖ΔW‖ / ‖W‖")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.5])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", "1.5"])
    ax.set_xlim(-0.05, 1.95)
    ax.set_ylim(0, 0.65)
    ax.set_title("Right after programming (t = 0), all 21 layers pooled", fontsize=9, color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plan_weight_error.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    d = load_existing()
    fig_existing(d)
    fig_sigma()
    fig_design()
    fig_pilot(d)
    fig_weight_error()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
