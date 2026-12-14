"""Weight error behind the stage 2 results (PLAN.md, section 6, "해석"). CPU only, no inference.

    cd src && python -m resnet18_stuck_fault.analyze_weight_error

The analog ResNet-18 is built with the same code as the inference runs (FaultInference.ConvertModel, noise
[0, 0, 0], seed 42), the tiles are drifted to 1 s, 1 day, 1 month, 1 year and the compensated weights
alpha * W(t) are read back from the tiles. alpha is what the inference uses: the GDC value of each tile for
naive, the fixed (1 + t/20)^0.024282 for the DCM family. Errors are relative to the norm of the ideal weights,
summed over all tiles:

    fault_error  = || alpha_f W_f(t) - alpha_0 W_0(t) || / || W ||     (faulty vs fault-free at the same time)
    drift_error  = || alpha_0 W_0(t) - W || / || W ||                  (fault-free vs ideal)
    total_error  = || alpha_f W_f(t) - W || / || W ||

Output: results/analysis_weight_error_vs_time.csv and figures/stage2_weight_error_vs_time.png
(Original; columns = SA-high 0.3 % / SA-low 3 %; fault_error over time, color / marker = mapping).
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU: inference runs may be using it

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from module.inference import InferenceCondition  # noqa: E402
from resnet18_prog_noise.run_inference import MAPPINGS, MODELS, load_models  # noqa: E402
from resnet18_stuck_fault.noise_fault import new_token  # noqa: E402
from resnet18_stuck_fault.plot_stage2 import (GRID, INK, INK_MUTED, MAPPING_LABEL, MAPPING_STYLE,  # noqa: E402
                                               MODEL_LABEL)
from resnet18_stuck_fault.run_inference import FaultInference  # noqa: E402

TIMES = {"1 s": 1, "1 day": 86400, "1 month": 2592000, "1 year": 31104000}
CASES = [("none", 0.0), ("high", 0.3), ("low", 3.0)]
MODEL_KEYS = ["original", "drr20", "drr40", "drr60"]
NOISE = [0, 0, 0]
SEED = 42


def compensated_weights(runner, model, name):
    """{time label: ([alpha * W(t) per tile], mean alpha)} for one analog model."""
    runner.model, runner.model_name = model, name
    cond = InferenceCondition(gdc=True, ideal_io=True, noise=NOISE, g_list=[0.1, 25], io_res_bits=[7, 9],
                              io_noise=[0.0, 0.0])
    runner._fault_seed, runner._token = SEED, new_token()
    torch.manual_seed(SEED)
    analog = runner.ConvertModel(cond)
    analog.eval()
    out = {}
    for label, t in TIMES.items():
        torch.manual_seed(SEED)
        analog.drift_analog_weights(t)
        weights, alphas = [], []
        for tile in analog.analog_tiles():
            if runner.mapping_method != "naive":                       # as in DenseNetInference.HWinference
                tile.alpha = torch.tensor((1 + t / 20) ** 0.024282, device=tile.alpha.device)
            alpha = float(tile.alpha)
            weights.append(tile.get_weights()[0].clone() * alpha)
            alphas.append(alpha)
        out[label] = (weights, float(np.mean(alphas)))
    return out


def norm_diff(a, b):
    return sum((x - y).pow(2).sum().item() for x, y in zip(a, b)) ** 0.5


def main():
    os.chdir(SRC_DIR)
    model_dict = load_models(MODEL_KEYS)
    rows = []
    for key in MODEL_KEYS:
        name = MODELS[key][0]
        model = model_dict[name]
        for mapping, (method, distortion) in MAPPINGS.items():
            kw = dict(model_dict=model_dict, n_rep_hw=1, gdc_list=[True], io_list=[True], g_list=[[0.1, 25]],
                      io_res_list=[[7, 9]], io_noise_list=[[0.0, 0.0]], compensation_alpha="auto",
                      mapping_method=method, distortion_f=distortion, noise_list=[NOISE])
            result = {}
            for kind, pct in CASES:
                runner = FaultInference(fault_kind="high" if kind == "none" else kind, fault_percent=pct, **kw)
                result[kind] = compensated_weights(runner, model, name)
            # ideal weights in the units of the tiles: fault-free, compensated, 1 s (drift error at 1 s is ~0)
            ideal = [p.detach().clone() for p in model.parameters() if p.dim() > 1]
            tiles0 = result["none"]["1 s"][0]
            ideal = [w.reshape(t.shape) for w, t in zip(ideal, tiles0)]
            den = sum(w.pow(2).sum().item() for w in ideal) ** 0.5
            for kind, pct in CASES:
                for label in TIMES:
                    w_f, alpha_f = result[kind][label]
                    w_0, alpha_0 = result["none"][label]
                    rows.append(dict(model=key, mapping=mapping, fault=kind, percent=pct, time=label,
                                     fault_error=norm_diff(w_f, w_0) / den, drift_error=norm_diff(w_0, ideal) / den,
                                     total_error=norm_diff(w_f, ideal) / den, alpha=alpha_f, alpha_no_fault=alpha_0))
            print(f"{key} {mapping} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(HERE, "results", "analysis_weight_error_vs_time.csv"), index=False)
    pd.set_option("display.width", 250)
    for value in ("fault_error", "drift_error", "alpha"):
        print("\n" + value)
        print(table.pivot_table(index=["model", "mapping", "fault"], columns="time", values=value)[list(TIMES)]
              .round(3).to_string())
    plot(table)


def plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(TIMES))
    for ax, (kind, title) in zip(axes, (("high", "SA-high 0.3%"), ("low", "SA-low 3%"))):
        for mapping, (color, marker) in MAPPING_STYLE.items():
            sel = table[(table.model == "original") & (table.mapping == mapping) & (table.fault == kind)]
            y = sel.set_index("time").loc[list(TIMES), "fault_error"].to_numpy()
            ax.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2, markeredgewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(list(TIMES))
        ax.set_ylim(bottom=0)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel("Time after programming", color=INK)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Weight error from the faults, ‖ΔW‖ / ‖W‖", color=INK)
    handles = [Line2D([], [], color=c, marker=m, markersize=7, linewidth=2, label=MAPPING_LABEL[k])
               for k, (c, m) in MAPPING_STYLE.items()]
    axes[0].legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    fig.suptitle(f"{MODEL_LABEL['original']}, noise [0, 0, 0]: weight error added by the faults, after drift "
                 "compensation", color=INK, fontsize=11)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "stage2_weight_error_vs_time.png")
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
