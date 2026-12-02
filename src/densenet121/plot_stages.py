"""Figures for stages 3-5 (one PNG per stage), from the raw per-repetition csv files.

    cd src && python -m densenet121.plot_stages --stage 3     # mapping comparison (vanilla model), 2 figures:
                                                              # drift noise 1 and drift noise 0 (DCM split)
    cd src && python -m densenet121.plot_stages --stage 4     # hybrid (DRR model x mapping)
    cd src && python -m densenet121.plot_stages --stage 5     # drift-coefficient variability split (incl. hybrid)

Line = mean over repetitions, band = +/- 1 std. Conditions that have not been run are simply missing.
The stage 2 figure is made by plot_stage2.py.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))

VANILLA = "vanilla-Densenet121"
SW_BASELINE = 94.06                    # S/W (digital) test accuracy of the vanilla model, %
SW_STYLE = dict(color="#0b0b0b", linewidth=1.0, linestyle=(0, (5, 3)))
DRR_LR = "0.0001"                      # fine-tuning lr is fixed to 1e-4
P_STAR = 0.4                           # best pruning ratio in stage 2 (lr 1e-4, both IO conditions)
IO_ROWS = [("True", "Ideal IO"), ("False", "Non-ideal IO (DAC 7 / ADC 9 bit)")]

# mapping label -> (mapping_method, distortion tag in the file name)
MAPPING_FILES = {"naive": ("naive", "0.0"), "pDCM33": ("DCM", "0.7"), "pDCM66": ("DCM", "0.3"), "DCM": ("DCM", "0.0")}
MAPPINGS = list(MAPPING_FILES)

GRAY, BLUE, RED, GREEN, YELLOW = "#52514e", "#2a78d6", "#e34948", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# (color, marker, linestyle); baseline is neutral and dashed
MAPPING_STYLE = {"naive": (GRAY, "x", "--"), "pDCM33": (BLUE, "o", "-"), "pDCM66": (YELLOW, "s", "-"),
                 "DCM": (GREEN, "^", "-")}
MODEL_STYLE = {"vanilla": (GRAY, "x", "--"), 0.4: (RED, "s", "-"), 0.6: (GREEN, "^", "-")}   # as in stage 2

MAJOR_TICKS = [1e0, 1e3, 1e6, 1e9]
MINOR_TICKS = [10.0 ** k for k in range(10)]


def drr_name(pruning):
    return f"Densenet121_p{pruning:g}_lr{DRR_LR}"


def noise_tag(x):
    return str([0, 0, int(x) if float(x).is_integer() else x])


def load(results_dir, mapping, ideal_io, drift_noise=1, tag=""):
    """mean / population std / number of reps per (model, time); None if the condition was not run."""
    method, distortion = MAPPING_FILES[mapping]
    name = (f"results_{method}_gdc-True_io-{ideal_io}_noise-{noise_tag(drift_noise)}"
            f"_io-res-[7, 9]_distortion-{distortion}_adabs-False_irdrop-False{tag}.csv")
    path = os.path.join(results_dir, "raw", name)
    if not os.path.exists(path):
        return None
    raw = pd.read_csv(path)
    return raw.groupby(["model", "Time (s)"])["Accuracy"].agg(
        mean="mean", std=lambda v: v.std(ddof=0), n="count").reset_index()


def band_line(ax, x, mean, std, style, label, open_marker=False, band_alpha=0.16):
    color, marker, linestyle = style
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=band_alpha, linewidth=0)
    edge_only = open_marker or marker == "x"
    return ax.plot(x, mean, color=color, marker=marker, markersize=4.5, linewidth=1.8, linestyle=linestyle,
                   markerfacecolor="white" if open_marker else color,
                   markeredgecolor=color if edge_only else "white",
                   markeredgewidth=1.2 if edge_only else 0.6, label=label)[0]


def style_axes(ax, log_time):
    if log_time:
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


def finish(fig, handles, order, title, n_reps, out, ncol=None, sw_last=False, top=0.93, stat_note=None):
    order = [k for k in order if k in handles]
    sw = Line2D([], [], label=f"S/W baseline ({SW_BASELINE:.2f} %)", **SW_STYLE)
    entries = [handles[k] for k in order]
    entries = entries + [sw] if sw_last else [sw] + entries
    fig.legend(entries, [h.get_label() for h in entries], loc="upper center", ncol=ncol or len(entries),
               frameon=False, bbox_to_anchor=(0.5, 0.955))
    reps = "no data" if not n_reps else (f"{min(n_reps)}" if len(n_reps) == 1 else f"{min(n_reps)}-{max(n_reps)}")
    fig.suptitle(f"{title} ({stat_note or f'line: mean, band: ±1 std, {reps} repetitions'})", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, top))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(f"{out}.png", dpi=200)
    plt.close(fig)
    print(f"saved {out}.png  (repetitions per condition: {reps})")


def mapping_figure(results_dir, out, drift_noise, title, stat_note=None):
    """vanilla model, one line per mapping; one panel per IO condition."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharex=True, sharey=True)
    handles, n_reps = {}, set()
    for c, (ideal_io, io_label) in enumerate(IO_ROWS):
        ax = axes[c]
        style_axes(ax, log_time=True)
        ax.set_title(io_label, fontsize=10, color=INK)
        ax.set_xlabel("Time after programming (s)")
        if c == 0:
            ax.set_ylabel("Accuracy (%)")
        missing = []
        for mapping in MAPPINGS:
            stats = load(results_dir, mapping, ideal_io, drift_noise=drift_noise)
            df = None if stats is None else stats[stats["model"] == VANILLA].sort_values("Time (s)")
            if df is None or df.empty:
                missing.append(mapping)
                continue
            label = "naive (GDC only)" if mapping == "naive" else mapping
            handles[mapping] = band_line(ax, df["Time (s)"], df["mean"], df["std"], MAPPING_STYLE[mapping], label)
            n_reps.update(df["n"])
        # naive mapping with the fixed alpha of the DCM family = "pDCM 0 %" (stage 7 extra run A, ideal IO only)
        stats = load(results_dir, "naive", ideal_io, drift_noise=drift_noise, tag="_alpha-fixed")
        if stats is not None:
            df = stats[stats["model"] == VANILLA].sort_values("Time (s)")
            handles["fixed"] = band_line(ax, df["Time (s)"], df["mean"], df["std"], (RED, "D", (0, (1, 1.5))),
                                         "naive, fixed alpha (pDCM 0 %)", open_marker=True)
        if missing:
            ax.text(0.03, 0.05, "not run yet: " + ", ".join(missing), transform=ax.transAxes,
                    fontsize=8, color=INK_MUTED)
    finish(fig, handles, MAPPINGS + ["fixed"], title, n_reps, out, stat_note=stat_note)


def stage3(results_dir, out_dir):
    """mapping comparison at drift noise 1, and the DCM split at drift noise 0 (no random term)."""
    mapping_figure(results_dir, os.path.join(out_dir, "stage3_mapping_accuracy_vs_time"), 1,
                   "DenseNet-121 / CIFAR-10, vanilla model: mapping comparison under PCM drift")
    mapping_figure(results_dir, os.path.join(out_dir, "stage3_dcm_split_drift_noise0"), 0,
                   "DenseNet-121 / CIFAR-10, vanilla model: DCM split at drift noise = 0",
                   stat_note="no random term, repetitions give identical values")


def stage4(results_dir, out_dir):
    """hybrid: one column per mapping, one line per model (vanilla / DRR); one row per IO condition."""
    models = [("vanilla", VANILLA, "vanilla (no pruning)"), (0.4, drr_name(0.4), "DRR, pruning ratio 0.4"),
              (0.6, drr_name(0.6), "DRR, pruning ratio 0.6")]
    fig, axes = plt.subplots(len(IO_ROWS), len(MAPPINGS), figsize=(13, 6.4), sharex=True, sharey=True)
    handles, n_reps = {}, set()
    for r, (ideal_io, io_label) in enumerate(IO_ROWS):
        for c, mapping in enumerate(MAPPINGS):
            ax = axes[r, c]
            style_axes(ax, log_time=True)
            if r == 0:
                ax.set_title("naive (GDC only)" if mapping == "naive" else mapping, fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"{io_label}\nAccuracy (%)")
            if r == len(IO_ROWS) - 1:
                ax.set_xlabel("Time after programming (s)")
            stats = load(results_dir, mapping, ideal_io)
            missing = []
            for key, model, label in models:
                df = None if stats is None else stats[stats["model"] == model].sort_values("Time (s)")
                if df is None or df.empty:
                    missing.append("vanilla" if key == "vanilla" else f"p{key:g}")
                    continue
                handles[key] = band_line(ax, df["Time (s)"], df["mean"], df["std"], MODEL_STYLE[key], label)
                n_reps.update(df["n"])
            if missing:
                ax.text(0.04, 0.05, "not run yet: " + ", ".join(missing), transform=ax.transAxes,
                        fontsize=8, color=INK_MUTED)
    finish(fig, handles, [m[0] for m in models],
           "DenseNet-121 / CIFAR-10: DRR model × mapping (hybrid) under PCM drift, fine-tuning lr = 1e-4",
           n_reps, os.path.join(out_dir, "stage4_hybrid_accuracy_vs_time"))


def stage5(results_dir, out_dir):
    """accuracy vs. scale of the drift-coefficient variability at three times; one row per IO condition.

    Colour = mapping. Solid line, filled marker = vanilla model; dashed line, open marker = DRR model
    (pruning P_STAR), i.e. DRR-only for naive and hybrid for the DCM family.
    """
    scales = [0, 0.25, 0.5, 1, 1.5]
    times = [(86400.0, "1 day"), (2592000.0, "1 month"), (31104000.0, "1 year")]
    colors = {"naive": (GRAY, "D"), "pDCM33": (BLUE, "o"), "pDCM66": (YELLOW, "s"), "DCM": (GREEN, "^")}
    methods = []     # (key, model, mapping, label, style, open_marker); legend is filled column by column
    for mapping in MAPPINGS:
        color, marker = colors[mapping]
        name = "naive (GDC only)" if mapping == "naive" else mapping
        methods.append((f"vanilla-{mapping}", VANILLA, mapping, f"vanilla + {name}", (color, marker, "-"), False))
        methods.append((f"drr-{mapping}", drr_name(P_STAR), mapping, f"DRR {P_STAR:g} + {name}",
                        (color, marker, (0, (4, 2))), True))
    fig, axes = plt.subplots(len(IO_ROWS), len(times), figsize=(12, 6.9), sharex=True, sharey=True)
    handles, n_reps = {}, set()
    for r, (ideal_io, io_label) in enumerate(IO_ROWS):
        rows = []
        for key, model, mapping, label, style, open_marker in methods:
            for scale in scales:
                stats = load(results_dir, mapping, ideal_io, drift_noise=scale)
                if stats is None:
                    continue
                df = stats[stats["model"] == model]
                rows.append(df.assign(method=key, scale=scale))
        data = pd.concat(rows) if rows else pd.DataFrame(columns=["method", "scale", "Time (s)", "mean", "std", "n"])
        for c, (t, t_label) in enumerate(times):
            ax = axes[r, c]
            style_axes(ax, log_time=False)
            ax.set_xticks(scales)
            ax.set_xticklabels([f"{s:g}" for s in scales])
            ax.set_xlim(-0.1, 1.6)
            if r == 0:
                ax.set_title(f"After {t_label}", fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"{io_label}\nAccuracy (%)")
            if r == len(IO_ROWS) - 1:
                ax.set_xlabel("Drift-coefficient variability (× nominal σ)")
            for key, model, mapping, label, style, open_marker in methods:
                df = data[(data["method"] == key) & (data["Time (s)"] == t)].sort_values("scale")
                if df.empty:
                    continue
                handles[key] = band_line(ax, df["scale"], df["mean"], df["std"], style, label,
                                         open_marker=open_marker, band_alpha=0.10)
                n_reps.update(df["n"])
    finish(fig, handles, [m[0] for m in methods],
           "DenseNet-121 / CIFAR-10: resilience to drift-coefficient variability, vanilla vs. DRR model per mapping",
           n_reps, os.path.join(out_dir, "stage5_drift_variability"), ncol=5, sw_last=True, top=0.90)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, nargs="+", choices=[3, 4, 5], default=[3, 4, 5])
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "figures"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    for stage in args.stage:
        {3: stage3, 4: stage4, 5: stage5}[stage](args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
