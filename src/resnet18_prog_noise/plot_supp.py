"""Supplementary figure for reviewer comment 14 (programming error), from results/raw/*.csv. PNG only.

    cd src && python -m resnet18_prog_noise.plot_supp

  figS_prog_noise_split.png
    (a) accuracy - Naive + GDC vs program noise scale p, Original model, after 1 day / 1 month / 1 year
        solid = program noise only with drift (noise [p, 0, 0]),
        dashed + open marker = + drift coefficient variation (noise [p, 0, 1])
    (b) accuracy - Naive + GDC vs inference time at p = 1, Original model, same two conditions
    (c) accuracy gain by DRR-40% (DRR-40% - Original, same mapping) after 1 month, one panel per condition,
        one nonideality added at a time: [p, 0, 0] -> [p, 0, 1] -> [p, 1, 1] (+ 1/f read noise)

Color / marker = mapping. Line = mean of the difference paired over the 10 seeds; no spread is drawn.
Panel titles (a)-(c) are not drawn; they are added by hand. Prints the plotted values.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from resnet18_prog_noise import plot_split as ps

OUT = ps.OUT
INK, INK_MUTED = ps.INK, ps.INK_MUTED
STYLE, LABEL = ps.MAPPING_STYLE, ps.MAPPING_LABEL            # naive / pDCM66 / DCM
ORIGINAL, DRR40 = ps.MODELS["Original"], ps.MODELS["DRR-40%"]
DASH = (0, (4, 2))
# labels of the noise conditions [program, read, drift coefficient variation] as written in the paper
CONDITIONS = {0.0: "program noise only with drift", 1.0: "+ drift coefficient variation"}
# (c): (panel title, noise list for the log, fixed read scale, drift scale)
GAIN_PANELS = [("program noise only with drift", "[p, 0, 0]", 0.0, 0.0),
               ("+ drift coefficient variation", "[p, 0, 1]", 0.0, 1.0),
               ("+ 1/f read noise", "[p, 1, 1]", 1.0, 1.0)]
P_NOMINAL = 1.0
T_GAIN = "1 month"


def draw(ax, x, mean, mapping, dashed=False):
    color, marker = STYLE[mapping]
    open_marker = dashed or marker == "x"
    ax.plot(x, mean, color=color, marker=marker, markersize=5 if not dashed else 4.5, linewidth=1.8 if not dashed else 1.3,
            linestyle=DASH if dashed else "-", markerfacecolor="white" if dashed else color,
            markeredgecolor=color if open_marker else "white", markeredgewidth=1.1 if open_marker else 0.6)


def diff_mean(wide, a, b, level):
    """mean over seeds of (column a - column b), per value of the index level."""
    return (wide[a] - wide[b]).dropna().groupby(level=level).mean()


def panels_vs_p(axes, data):
    """(a) mapping - naive vs p, one axis per time; Original model."""
    for ax, (t_label, t) in zip(axes, ps.TIMES.items()):
        ax.axhline(0, color=INK, linewidth=1.0)
        for d in CONDITIONS:
            st = ps.sweep(data, "p", 0.0, d)
            st = st[(st["Time (s)"] == t) & (st.model == ORIGINAL)]
            wide = st.pivot_table(index=["p", "rep"], columns="mapping", values="Accuracy")
            for m in ("pDCM66", "DCM"):
                mean = diff_mean(wide, m, "naive", "p")
                draw(ax, mean.index.to_numpy(), mean, m, dashed=d == 1.0)
                print(f"(a) {t_label:8s} [p, 0, {d:g}] {m:7s} " + "  ".join(f"{v:+.2f}" for v in mean))
        ps.set_xticks(ax, sorted(data[(data.r == 0) & (data.d == 0)].p.unique()))
        ax.set_xlabel("Program noise scale p")
        ax.annotate(f"After {t_label}", (0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=11, color=INK)
        ps.clean(ax)
    axes[0].set_ylabel("Accuracy − Naive + GDC (%p)")
    axes[0].set_ylim(-9.2, 8.8)
    axes[0].set_yticks(range(-8, 9, 2))
    axes[0].annotate("Naive + GDC", (0.0, 0.0), xytext=(2, -3), textcoords="offset points", fontsize=9.5, color=INK_MUTED, va="top")
    axes[0].legend(handles=[Line2D([], [], color=INK_MUTED, linewidth=1.8, label=CONDITIONS[0.0]),
                            Line2D([], [], color=INK_MUTED, linewidth=1.3, linestyle=DASH, marker="o", markersize=4.5,
                                   markerfacecolor="white", markeredgecolor=INK_MUTED, label=CONDITIONS[1.0])],
                   frameon=False, fontsize=9.5, loc="lower left", handlelength=2.6, borderaxespad=0.3)


def panel_vs_time(ax, data):
    """(b) mapping - naive vs time at the nominal programming noise; Original model."""
    ax.axhline(0, color=INK, linewidth=1.0)
    for d in CONDITIONS:
        s = data[(data.p == P_NOMINAL) & (data.r == 0) & (data.d == d) & (data.model == ORIGINAL)]
        wide = s.pivot_table(index=["Time (s)", "rep"], columns="mapping", values="Accuracy")
        for m in ("pDCM66", "DCM"):
            mean = diff_mean(wide, m, "naive", "Time (s)")
            draw(ax, mean.index.to_numpy(), mean, m, dashed=d == 1.0)
            print(f"(b) [1, 0, {d:g}] {m:7s} " + "  ".join(f"{v:+.2f}" for v in mean))
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2e9)
    ax.set_xlabel("Inference time (s)")
    ax.set_ylabel("Accuracy − Naive + GDC (%p)")
    for t_label, t in ps.TIMES.items():
        ax.axvline(t, color=INK_MUTED, linewidth=0.6, linestyle=(0, (1, 3)), zorder=0.5)
        ax.annotate(t_label, (t, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -3), textcoords="offset points",
                    rotation=90, ha="right", va="top", fontsize=9.5, color=INK_MUTED)
    ps.clean(ax)


def panels_drr_gain(axes, data):
    """(c) DRR-40% - Original of the same mapping after T_GAIN; one axis per condition."""
    t = ps.TIMES[T_GAIN]
    axis = "p"
    for ax, (title, noise, fixed, d) in zip(axes, GAIN_PANELS):
        ax.axhline(0, color=INK, linewidth=1.0)
        st = ps.sweep(data, axis, fixed, d)
        st = st[st["Time (s)"] == t]
        for m in STYLE:
            wide = st[st.mapping == m].pivot_table(index=[axis, "rep"], columns="model", values="Accuracy")
            mean = diff_mean(wide, DRR40, ORIGINAL, axis)
            draw(ax, mean.index.to_numpy(), mean, m)
            print(f"(c) {noise} {m:7s} " + "  ".join(f"{v:+.2f}" for v in mean))
        ps.set_xticks(ax, sorted(st[axis].unique()))
        ax.set_xlabel("Program noise scale p")
        ax.annotate(title, (0.04, 0.95), xycoords="axes fraction", ha="left", va="top", fontsize=11.5, color=INK)
        ps.clean(ax)
    axes[0].set_ylabel("Accuracy gain by DRR-40% (%p)")
    axes[0].set_ylim(-0.8, 3.0)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                         "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    data = ps.load()

    fig = plt.figure(figsize=(13.0, 8.6))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.45], hspace=0.27, left=0.065, right=0.99, top=0.93, bottom=0.075)
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[3.0, 1.0], wspace=0.17)
    row_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=top[0], wspace=0.06)
    row_c = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.06)

    ax_a = fig.add_subplot(row_a[0])
    axes_a = [ax_a] + [fig.add_subplot(row_a[k], sharey=ax_a) for k in (1, 2)]
    panels_vs_p(axes_a, data)
    panel_vs_time(fig.add_subplot(top[1]), data)
    ax_c = fig.add_subplot(row_c[0])
    axes_c = [ax_c] + [fig.add_subplot(row_c[k], sharey=ax_c) for k in (1, 2)]
    panels_drr_gain(axes_c, data)
    for ax in axes_a[1:] + axes_c[1:]:
        ax.tick_params(labelleft=False)

    handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], linewidth=1.8, markersize=5,
                      markeredgecolor=STYLE[m][0] if STYLE[m][1] == "x" else "white", label=LABEL[m]) for m in STYLE]
    fig.legend(handles=handles, frameon=False, fontsize=12, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.995))
    path = os.path.join(OUT, "figS_prog_noise_split.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
