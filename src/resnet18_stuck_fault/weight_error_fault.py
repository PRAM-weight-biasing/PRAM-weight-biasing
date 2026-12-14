# -*- coding: utf-8 -*-
"""Relative weight error caused by stuck-at faults alone (t = 0, no other noise), per model and mapping. CPU only.

    cd src && python -m resnet18_stuck_fault.weight_error_fault

weight -> (G+, G-) -> a fraction f of the cells is replaced by the stuck conductance -> weight, with the project's
converter called directly (no aihwkit tile). Error = ||W_fault - W|| / ||W||, pooled over all conv / linear layers.

  stuck-at-low  (SA-low) : G = g_min = 0.1 uS
  stuck-at-high (SA-high): G = g_max = 25 uS

Every cell (G+ and G- separately) gets one uniform random number u; the cell is faulty if u < f. The same u is
used for every f, mapping and fault type, so the fault sets are nested and identical across methods.

Writes results/precalc_weight_error.csv and figures/plan_weight_error.png (used to choose the fault levels of PLAN.md).
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU: inference runs may be using it

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from module.g_converter import MappedConductanceConverter, SinglePairConductanceConverter  # noqa: E402
from resnet18_prog_noise.run_inference import MODELS, load_models  # noqa: E402

G_MIN, G_MAX = 0.1, 25.0
STUCK = {"SA-low": G_MIN, "SA-high": G_MAX}
DISTORTION = {"naive": None, "pDCM33": 2 / 3, "pDCM66": 1 / 3, "DCM": 0.0}
MODEL_ORDER = [("original", 0), ("drr20", 20), ("drr40", 40), ("drr60", 60), ("drr80", 80)]
LEVELS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 2e-1]      # fraction of cells
GRAY, BLUE, GREEN, YELLOW = "#52514e", "#2a78d6", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {"naive": (GRAY, "x", "Naive"), "pDCM33": (BLUE, "o", "pDCM 33%"), "pDCM66": (YELLOW, "s", "pDCM 66%"),
         "DCM": (GREEN, "^", "DCM")}
# weight error of programming noise at p = 1 (resnet18_prog_noise/PLAN.md, section 3.4), Original model
REF = {"naive, prog. noise p = 1": 0.15, "DCM, prog. noise p = 1": 0.39}


def converter(mapping):
    if DISTORTION[mapping] is None:
        return SinglePairConductanceConverter(g_max=G_MAX, g_min=G_MIN)
    return MappedConductanceConverter(g_max=G_MAX, g_min=G_MIN, distortion_f=DISTORTION[mapping], profile="1month")


def main():
    os.chdir(SRC_DIR)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    rows = []
    for label, ratio in MODEL_ORDER:
        model = load_models([label])[MODELS[label][0]]
        layers = [m.weight.detach().flatten(1) if m.weight.dim() > 2 else m.weight.detach()
                  for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        gen = torch.Generator().manual_seed(0)
        uniforms = [(torch.rand(w.shape, generator=gen), torch.rand(w.shape, generator=gen)) for w in layers]
        den = sum(w.pow(2).sum().item() for w in layers)
        n_weights = sum(w.numel() for w in layers)
        n_zero = sum((w == 0).sum().item() for w in layers)
        for mapping in DISTORTION:
            conv = converter(mapping)
            for fault, g_stuck in STUCK.items():
                for f in LEVELS:
                    num = num_zero = 0.0
                    for w, (u_p, u_m) in zip(layers, uniforms):
                        (gp, gm), prm = conv.convert_to_conductances(w)
                        gp = torch.where(u_p < f, torch.full_like(gp, g_stuck), gp)
                        gm = torch.where(u_m < f, torch.full_like(gm, g_stuck), gm)
                        err2 = (conv.convert_back_to_weights([gp, gm], prm) - w).pow(2)
                        num += err2.sum().item()
                        num_zero += err2[w == 0].sum().item()      # part that lands on pruned (zero) weights
                    rows.append([label, ratio, mapping, fault, f, (num / den) ** 0.5, num_zero / max(num, 1e-30),
                                 n_weights, n_zero / n_weights])
        print(f"{label}: done", flush=True)
    df = pd.DataFrame(rows, columns=["model", "drr_ratio", "mapping", "fault", "fault_fraction", "rel_weight_error",
                                     "error_share_on_zero_weights", "n_weights", "zero_weight_fraction"])
    df.to_csv(os.path.join(HERE, "results", "precalc_weight_error.csv"), index=False)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    ticks = [0.001, 0.01, 0.1, 1, 10]
    for ax, fault in zip(axes, STUCK):
        # Original only: DRR-20/40/60% are within 0.92-1.11x of it, DRR-80% up to 1.33x (csv has all models)
        for mapping in ("naive", "pDCM33", "pDCM66", "DCM"):
            color, marker, name = STYLE[mapping]
            s = df[(df.model == "original") & (df.mapping == mapping) & (df.fault == fault)].sort_values("fault_fraction")
            ax.plot(s.fault_fraction * 100, s.rel_weight_error, color=color, marker=marker, markersize=5,
                    linewidth=1.7, linestyle="--" if mapping == "naive" else "-", label=name,
                    markeredgecolor=color if marker == "x" else "white", markeredgewidth=1.2 if marker == "x" else 0.6)
        for text, y in REF.items():
            ax.axhline(y, color=INK_MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.text(0.02, y * 1.07, text, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7,
                    color=INK_MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 8)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlabel(f"{fault} cells (%)")
        ax.set_title(f"{fault}  (G = {STUCK[fault]:g} µS)", fontsize=9, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Relative weight error  ‖ΔW‖ / ‖W‖")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Original ResNet-18, stuck-at faults only (t = 0, no other noise), all layers pooled", fontsize=9.5,
                 color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "plan_weight_error.png"), dpi=200)

    pd.set_option("display.width", 250)
    for fault in STUCK:
        for label in ("original", "drr40"):
            s = df[(df.fault == fault) & (df.model == label)]
            print(f"\n{fault} / {label}: relative weight error (columns = fault %)")
            print(s.assign(pct=s.fault_fraction * 100).pivot(index="mapping", columns="pct", values="rel_weight_error")
                  .round(3).to_string())
    s = df[(df.model != "original") & (df.fault_fraction == 1e-3)]
    print("\nshare of the squared error that lands on pruned (zero) weights, f = 0.1 %")
    print(s.pivot(index=["fault", "mapping"], columns="drr_ratio", values="error_share_on_zero_weights").round(3).to_string())
    print(df.drop_duplicates("model")[["model", "n_weights", "zero_weight_fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
