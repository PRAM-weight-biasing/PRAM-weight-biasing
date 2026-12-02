# -*- coding: utf-8 -*-
"""Relative weight error right after programming (t = 0, programming noise only), per model and mapping. CPU only.

    cd src && python -m resnet18_prog_noise.weight_error

weight -> (G+, G-) -> programming noise -> weight, with the project's converter and noise model called directly
(no aihwkit tile). Error = ||W_prog - W|| / ||W||, pooled over all conv / linear layers.
Writes results/weight_error_by_model.csv and figures/stage4_weight_error_vs_drr.png.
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

from module.g_converter import MappedConductanceConverter  # noqa: E402
from module.noise_pcm import TestNoiseModel  # noqa: E402
from resnet18_prog_noise.run_inference import MODELS, load_models  # noqa: E402

DISTORTION = {"naive": None, "pDCM33": 2 / 3, "pDCM66": 1 / 3, "DCM": 0.0}
MODEL_ORDER = [("original", 0), ("drr20", 20), ("drr40", 40), ("drr60", 60), ("drr80", 80)]
LEVELS = [0.25, 0.5, 0.75, 1.0, 1.5]
GRAY, BLUE, GREEN, YELLOW = "#52514e", "#2a78d6", "#008300", "#eda100"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {"naive": (GRAY, "x", "Naive"), "pDCM33": (BLUE, "o", "pDCM 33%"), "pDCM66": (YELLOW, "s", "pDCM 66%"),
         "DCM": (GREEN, "^", "DCM")}


def noise_model(mapping, p):
    conv = None
    if DISTORTION[mapping] is not None:
        conv = MappedConductanceConverter(g_max=25, g_min=0.1, distortion_f=DISTORTION[mapping], profile="1month")
    return TestNoiseModel(g_max=25, g_min=0.1, prog_noise_scale=p, read_noise_scale=0, drift_noise_scale=0,
                          g_converter=conv)


def main():
    os.chdir(SRC_DIR)
    rows = []
    for label, ratio in MODEL_ORDER:
        model = load_models([label])[MODELS[label][0]]
        layers = [m.weight.detach().flatten(1) if m.weight.dim() > 2 else m.weight.detach()
                  for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        n_weights = sum(w.numel() for w in layers)
        # weights relative to the largest weight of their layer (this is what is mapped to conductance)
        rel = torch.cat([(w.abs() / w.abs().max()).flatten() for w in layers])
        for mapping in DISTORTION:
            for p in LEVELS:
                torch.manual_seed(0)
                nm = noise_model(mapping, p)
                num = den = 0.0
                for w in layers:
                    (gp, gm), prm = nm.g_converter.convert_to_conductances(w)
                    w2 = nm.g_converter.convert_back_to_weights(
                        [nm.apply_programming_noise_to_conductance(gp), nm.apply_programming_noise_to_conductance(gm)], prm)
                    num += (w2 - w).pow(2).sum().item()
                    den += w.pow(2).sum().item()
                rows.append([label, ratio, mapping, p, (num / den) ** 0.5, n_weights, rel.mean().item(),
                             rel.pow(2).mean().sqrt().item()])
        print(f"{label}: done", flush=True)
    df = pd.DataFrame(rows, columns=["model", "drr_ratio", "mapping", "prog", "rel_weight_error", "n_weights",
                                     "mean_abs_w_over_layer_max", "rms_w_over_layer_max"])
    df.to_csv(os.path.join(HERE, "results", "weight_error_by_model.csv"), index=False)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    at1 = df[df.prog == 1.0]
    for mapping, (color, marker, name) in STYLE.items():
        s = at1[at1.mapping == mapping].sort_values("drr_ratio")
        ax.plot(s.drr_ratio, s.rel_weight_error, color=color, marker=marker, markersize=5.5, linewidth=1.8,
                linestyle="--" if mapping == "naive" else "-",
                markeredgecolor=color if marker == "x" else "white", markeredgewidth=1.3 if marker == "x" else 0.7)
        ax.annotate(f"{name}  {s.rel_weight_error.iloc[-1]:.2f}", (80, s.rel_weight_error.iloc[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["Original", "20", "40", "60", "80"])
    ax.set_xlim(-4, 112)
    ax.set_ylim(0, None)
    ax.set_xlabel("DRR pruning ratio (%)")
    ax.set_ylabel("Relative weight error  ‖ΔW‖ / ‖W‖")
    ax.set_title("Right after programming (t = 0), p = 1, all layers pooled", fontsize=9, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "stage4_weight_error_vs_drr.png"), dpi=200)
    print(at1.pivot(index="drr_ratio", columns="mapping", values="rel_weight_error").round(3).to_string())
    print(df.drop_duplicates("model")[["model", "mean_abs_w_over_layer_max", "rms_w_over_layer_max"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
