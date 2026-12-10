"""Stage 7 figures: the paper's ResNet-18 figure set redrawn for DenseNet-121 (same panels, same conditions).

    cd src && python -m densenet121.plot_stage7

Three PNGs (DCM / DRR / Hybrid), plus the hybrid figure at DAC 7 / ADC 7 bit if run_stage7 --part H77 was run. Colours and legend names follow the paper figures so the two
networks can be compared panel by panel. Line = mean, band = +/- 1 std over repetitions.
Panels whose data do not exist yet are left empty with a note.
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import LogFormatterMathtext, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))

VANILLA = "vanilla-Densenet121"
SW_BASELINE = 94.06
ONE_MONTH = 2592000.0
SCALES = [0, 0.25, 0.5, 1, 1.5]
P_STAR = 0.4

# colours of the paper figures (MATLAB default order)
BLUE, ORANGE, YELLOW, PURPLE, GREEN, BLACK = "#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#000000"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BAR = "#0072BD"

MAPPING_FILES = {"naive": ("naive", "0.0"), "pDCM33": ("DCM", "0.7"), "pDCM66": ("DCM", "0.3"), "DCM": ("DCM", "0.0")}
DCM_SERIES = [("DCM", "DCM (pDCM 100%)", BLUE), ("pDCM66", "pDCM 66%", ORANGE), ("pDCM33", "pDCM 33%", YELLOW)]
DRR_SERIES = [(None, "Original", BLACK), (0.2, "DRR-20%", ORANGE), (0.4, "DRR-40%", YELLOW),
              (0.6, "DRR-60%", PURPLE), (0.8, "DRR-80%", GREEN)]


def model_name(pruning):
    return VANILLA if pruning is None else f"Densenet121_p{pruning:g}_lr0.0001"


def load(dirs, mapping, ideal_io, noise=1, io_res=(7, 9), tag=""):
    """per-(model, time) mean / std / n of one condition; rows of all given folders are merged."""
    method, distortion = MAPPING_FILES[mapping]
    x = int(noise) if float(noise).is_integer() else noise
    name = (f"results_{method}_gdc-True_io-{ideal_io}_noise-{[0, 0, x]}_io-res-{list(io_res)}"
            f"_distortion-{distortion}_adabs-False_irdrop-False{tag}.csv")
    frames = [pd.read_csv(os.path.join(d, "raw", name)) for d in dirs if os.path.exists(os.path.join(d, "raw", name))]
    if not frames:
        return pd.DataFrame(columns=["model", "Time (s)", "mean", "std", "n"])
    raw = pd.concat(frames).drop_duplicates(["model", "rep", "Time (s)"])
    return raw.groupby(["model", "Time (s)"])["Accuracy"].agg(
        mean="mean", std=lambda v: v.std(ddof=0), n="count").reset_index()


def at_month(dirs, model, mapping, ideal_io, io_res=(7, 9), scales=SCALES):
    """accuracy at 1 month as a function of the drift-noise scale."""
    rows = []
    for x in scales:
        s = load(dirs, mapping, ideal_io, noise=x, io_res=io_res)
        s = s[(s["model"] == model) & (s["Time (s)"] == ONE_MONTH)]
        if len(s):
            rows.append(dict(x=x, mean=s["mean"].iloc[0], std=s["std"].iloc[0], n=s["n"].iloc[0]))
    return pd.DataFrame(rows, columns=["x", "mean", "std", "n"])


def line(ax, x, mean, std, color, label, linestyle="-", marker="o"):
    if len(x) == 0:
        return
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    ax.plot(x, mean, color=color, marker=marker, markersize=4.5, linewidth=1.8, linestyle=linestyle, label=label)


def base_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def baseline(ax):
    ax.axhline(SW_BASELINE, color=BLACK, linewidth=1.0, linestyle=(0, (5, 3)), zorder=1.5, label="Baseline (S/W)")


def time_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([1e0, 1e3, 1e6, 1e9])
    ax.set_xticks([10.0 ** k for k in range(10)], minor=True)
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(10 ** -0.4, 10 ** 9.4)


def scale_axis(ax):
    ax.set_xticks(SCALES)
    ax.set_xticklabels([f"{s:g}" for s in SCALES])
    ax.set_xlim(-0.08, 1.58)


def finish_axes(ax, empty_note="no data yet", legend=True, **legend_kw):
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) <= 1:
        ax.text(0.5, 0.5, empty_note, transform=ax.transAxes, ha="center", va="center", fontsize=9, color=INK_MUTED)
    if handles and legend:
        ax.legend(**{**dict(fontsize=7.5, frameon=True, framealpha=0.9, edgecolor=GRID, loc="best"), **legend_kw})


ENERGY_SERIES = [("relative_batchmax", "input scale: batch max (as ResNet-18 in the paper)", BAR),
                 ("relative_vectormax", "input scale: per-vector max (as simulated)", "#9cc3e6")]


def bars(ax, labels, values, title, xlabel=""):
    """grouped bars; values = one (batchmax, vectormax) pair of relative energies per label, or None."""
    base_axes(ax, title, xlabel, "Relative MVM energy")
    known = [v for v in values if v is not None]
    if not known:
        ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", va="center", fontsize=9, color=INK_MUTED)
        return
    width = 0.38
    for k, (_, series_label, color) in enumerate(ENERGY_SERIES):
        offset = (k - 0.5) * width
        for i, v in enumerate(values):
            if v is None:
                continue
            ax.bar(i + offset, v[k], color=color, width=width - 0.04, label=series_label if i == 0 else None)
            ax.text(i + offset, v[k], f"{v[k]:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(list(range(len(labels))))
    ax.set_xticklabels(labels, rotation=25 if max(len(l) for l in labels) > 6 else 0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(v) for v in known) * 1.32)
    ax.legend(fontsize=7, frameon=False, loc="upper left")


def energy(power_csv):
    """{(model, mapping): (relative energy with batch-max scale, with per-vector-max scale)}, vs. vanilla + naive"""
    if not os.path.exists(power_csv):
        return {}
    df = pd.read_csv(power_csv)
    return {(r["model"], r["mapping"]): tuple(r[column] for column, _, _ in ENERGY_SERIES) for _, r in df.iterrows()}


def save(fig, title, out):
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".png", dpi=200)
    plt.close(fig)
    print(f"saved {out}.png")


def fig_dcm(dirs, s7, rel, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    # (1) accuracy vs. time, drift noise 0, ideal IO, fixed alpha for every mapping
    ax = axes[0]
    base_axes(ax, "Ideal IO, drift noise = 0", "Inference time (s)", "Accuracy (%)")
    time_axis(ax)
    baseline(ax)
    for mapping, label, color in DCM_SERIES:
        s = load(dirs, mapping, True, noise=0)
        s = s[s["model"] == VANILLA].sort_values("Time (s)")
        line(ax, s["Time (s)"], s["mean"], s["std"], color, label)
    s = load(dirs, "naive", True, noise=0, tag="_alpha-fixed")
    s = s[s["model"] == VANILLA].sort_values("Time (s)")
    line(ax, s["Time (s)"], s["mean"], s["std"], PURPLE, "Naive (pDCM 0%)")
    finish_axes(ax)
    # (2) accuracy at 1 month vs. drift noise variation, ideal IO
    ax = axes[1]
    base_axes(ax, "Ideal IO", "Drift noise variation", "Accuracy at 1-month (%)")
    scale_axis(ax)
    baseline(ax)
    for mapping, label, color in DCM_SERIES:
        s = at_month(dirs, VANILLA, mapping, True)
        line(ax, s["x"], s["mean"], s["std"], color, label)
    finish_axes(ax)
    # (3) energy
    labels = ["Naive", "pDCM 33%", "pDCM 66%", "DCM"]
    bars(axes[2], labels, [rel.get((VANILLA, m)) for m in ("naive", "pDCM33", "pDCM66", "DCM")], "MVM energy")
    save(fig, "DCM  (DenseNet-121 / CIFAR-10)", os.path.join(out_dir, "stage7_dcm"))


def at_resolution(dirs, model, adc_bits=(7, 8, 9, 10)):
    """accuracy at 1 month (naive mapping, drift noise 1) as a function of the ADC resolution; DAC 7 bit."""
    rows = []
    for adc in adc_bits:
        s = load(dirs, "naive", False, noise=1, io_res=(7, adc))
        s = s[(s["model"] == model) & (s["Time (s)"] == ONE_MONTH)]
        if len(s):
            rows.append(dict(x=adc, mean=s["mean"].iloc[0], std=s["std"].iloc[0], n=s["n"].iloc[0]))
    return pd.DataFrame(rows, columns=["x", "mean", "std", "n"])


def fig_drr(dirs, s7, rel, out_dir):
    # the paper's 4th panel (accuracy vs. ADC resolution) needs run_stage7 --part ADC2 (or ADC); 9 bit alone is not drawn
    resolution = {pruning: at_resolution(dirs, model_name(pruning)) for pruning, _, _ in DRR_SERIES}
    with_resolution = any((r["x"] != 9).any() for r in resolution.values())
    fig, axes = plt.subplots(1, 4 if with_resolution else 3, figsize=(17.3 if with_resolution else 13, 3.9))
    # (1) accuracy vs. time, ideal IO, drift noise 0 (dashed: naive with the fixed alpha instead of GDC)
    ax = axes[0]
    base_axes(ax, "Ideal IO, drift noise = 0", "Inference time (s)", "Accuracy (%)")
    time_axis(ax)
    baseline(ax)
    s_all = load(dirs, "naive", True, noise=0)
    for pruning, label, color in DRR_SERIES:
        s = s_all[s_all["model"] == model_name(pruning)].sort_values("Time (s)")
        line(ax, s["Time (s)"], s["mean"], s["std"], color, label)
    s = load(dirs, "naive", True, noise=0, tag="_alpha-fixed")
    s = s[s["model"] == VANILLA].sort_values("Time (s)")
    line(ax, s["Time (s)"], s["mean"], s["std"], BLACK, "Original, fixed alpha", linestyle="--")
    finish_axes(ax)
    # (2) accuracy at 1 month vs. drift noise variation, ideal IO
    ax = axes[1]
    base_axes(ax, "Ideal IO", "Drift noise variation", "Accuracy at 1-month (%)")
    scale_axis(ax)
    baseline(ax)
    for pruning, label, color in DRR_SERIES:
        s = at_month(dirs, model_name(pruning), "naive", True)
        line(ax, s["x"], s["mean"], s["std"], color, label)
    finish_axes(ax, legend=False)      # same series and colours as the first panel; a legend here hides data
    # (3) energy vs. pruning ratio
    bars(axes[2], ["0", "20", "40", "60", "80"],
         [rel.get((model_name(p), "naive")) for p in (None, 0.2, 0.4, 0.6, 0.8)],
         "MVM energy (naive mapping)", "DRR pruning ratio (%)")
    # (4) accuracy at 1 month vs. output (ADC) resolution, DAC 7 bit, drift noise 1
    if with_resolution:
        ax = axes[3]
        base_axes(ax, "Non-ideal IO (DAC 7 bit), drift noise = 1", "Output resolution (bit)", "Accuracy at 1-month (%)")
        bits = sorted({int(x) for r in resolution.values() for x in r["x"]})
        ax.set_xticks(bits)
        ax.set_xlim(bits[0] - 0.1, bits[-1] + 0.1)
        baseline(ax)
        for pruning, label, color in DRR_SERIES:
            r = resolution[pruning]
            line(ax, r["x"], r["mean"], r["std"], color, label)
        finish_axes(ax, legend=False)
    save(fig, "DRR  (DenseNet-121 / CIFAR-10, fine-tuning lr = 1e-4)", os.path.join(out_dir, "stage7_drr"))


def fig_hybrid(dirs, s7, rel, out_dir, io_res=(7, 9), with_original=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    drr = model_name(P_STAR)
    ax = axes[0]
    base_axes(ax, f"Non-ideal IO (DAC {io_res[0]} / ADC {io_res[1]} bit)", "Drift noise variation",
              "Accuracy at 1-month (%)")
    scale_axis(ax)
    baseline(ax)
    series = [(drr, "naive", "DRR", BLUE), (VANILLA, "DCM", "DCM", ORANGE),
              (drr, "DCM", "DCM+DRR", YELLOW), (drr, "pDCM66", "pDCM+DRR", PURPLE)]
    if with_original:
        series.insert(0, (VANILLA, "naive", "Original", BLACK))
    for model, mapping, label, color in series:
        s = at_month(dirs, model, mapping, False, io_res=io_res)
        line(ax, s["x"], s["mean"], s["std"], color, label)
    # with the Original curve "best" puts the legend on the DRR curve; the gap between the curves fits 3 rows
    finish_axes(ax, **(dict(loc="center", ncol=2) if with_original else {}))
    bars(axes[1], ["Original", "DRR", "DCM", "DCM+DRR", "pDCM+DRR"],
         [rel.get((VANILLA, "naive")), rel.get((drr, "naive")), rel.get((VANILLA, "DCM")),
          rel.get((drr, "DCM")), rel.get((drr, "pDCM66"))], "MVM energy")
    save(fig, f"Hybrid  (DenseNet-121 / CIFAR-10, DRR = pruning {P_STAR:g}, pDCM = 66%)",
         os.path.join(out_dir, "stage7_hybrid" if tuple(io_res) == (7, 9) else f"stage7_hybrid_dac{io_res[0]}_adc{io_res[1]}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "figures"))
    args = parser.parse_args()
    s7 = os.path.join(args.results_dir, "stage7")
    dirs = [args.results_dir, s7]
    rel = energy(os.path.join(args.results_dir, "power", "array_energy.csv"))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig_dcm(dirs, s7, rel, args.out_dir)
    fig_drr(dirs, s7, rel, args.out_dir)
    fig_hybrid(dirs, s7, rel, args.out_dir)
    if glob.glob(os.path.join(glob.escape(s7), "raw", "*io-res-[[]7, 7[]]*.csv")):       # run_stage7 --part H77
        fig_hybrid(dirs, s7, rel, args.out_dir, io_res=(7, 7))
    if glob.glob(os.path.join(glob.escape(s7), "raw", "results_DCM*io-res-[[]7, 8[]]*.csv")):  # run_stage7 --part H78
        fig_hybrid(dirs, s7, rel, args.out_dir, io_res=(7, 8), with_original=True)


if __name__ == "__main__":
    main()
