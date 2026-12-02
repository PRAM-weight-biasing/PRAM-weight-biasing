"""Weight distribution before / after DRR (vanilla vs. pruned + retrained), both networks.

    cd src && python -m densenet121.plot_weights

Left:   linear scale, one DRR model per network (P_STAR). Weights are divided by the pruning threshold of their
        layer (the p-quantile of |w| of the vanilla layer) and split by position: positions that were pruned
        and positions that were kept. The y axis is zoomed; the peak of the pruned group is cut off.
        (Without the split a linear axis only shows a sharper peak and heavier tails: the pruned group sits
        inside the central bin.)
Middle: log10|w| of all Conv2d / Linear layers pooled (exact zeros are left out and counted in the legend).
Right:  |w| / (largest |w| of the layer), the quantity the naive mapping turns into conductance
        (G = g_min + (g_max - g_min) * |w| / max|w|), log y. The legend gives its mean, which is
        proportional to the summed conductance above g_min.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torch.nn import Conv2d, Linear

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

GRAY = "#52514e"
COLORS = {0.2: "#2a78d6", 0.4: "#e34948", 0.6: "#008300", 0.8: "#eda100"}       # pruning ratio, as in stage 2
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PRUNINGS = [0.2, 0.4, 0.6, 0.8]
P_STAR = {"DenseNet-121": 0.4, "ResNet-18": 0.6}          # DRR model shown in the linear panel
PRUNED_COLOR, KEPT_COLOR = "#2a78d6", "#eda100"


def load(network):
    """[(label, color, model)]: vanilla first, then the DRR models (fine-tuning lr 1e-4)."""
    if network == "DenseNet-121":
        from densenet121.model_loader_dn import DenseNetLoader
        specs = ["vanilla"] + [f"p{p}@1e-4" for p in PRUNINGS]
        models = DenseNetLoader.load_models(specs)
        ordered = [models[DenseNetLoader.model_name(s)] for s in specs]
    else:
        from module.model_loader import ModelLoader
        models = ModelLoader.load_models('2')
        ordered = [models["vanilla-Resnet18"]] + [models[f"Resnet18_p{p}"] for p in PRUNINGS]
    labels = ["vanilla"] + [f"DRR {int(p * 100)} %" for p in PRUNINGS]
    return list(zip(labels, [GRAY] + [COLORS[p] for p in PRUNINGS], ordered))


def weights(model):
    """(raw weights, |w| / layer max) of all Conv2d / Linear layers, pooled."""
    raw, rel = [], []
    for module in model.modules():
        if isinstance(module, (Conv2d, Linear)):
            w = module.weight.detach().flatten().double().numpy()
            raw.append(w)
            rel.append(np.abs(w) / np.abs(w).max())
    return np.concatenate(raw), np.concatenate(rel)


def split_by_position(vanilla, drr, pruning):
    """w / (pruning threshold of the layer) for the vanilla model and, split by position, for the DRR model."""
    van, pruned, kept = [], [], []
    layers = lambda m: [x.weight.detach().flatten().double().numpy() for x in m.modules() if isinstance(x, (Conv2d, Linear))]
    for v, w in zip(layers(vanilla), layers(drr)):
        tau = np.quantile(np.abs(v), pruning)
        if tau <= 0:
            continue
        mask = np.abs(v) <= tau
        van.append(v / tau)
        pruned.append(w[mask] / tau)
        kept.append(w[~mask] / tau)
    return np.concatenate(van), np.concatenate(pruned), np.concatenate(kept)


def linear_panel(ax, network, models):
    pruning = P_STAR[network]
    by_label = {label: model for label, _, model in models}
    van, pruned, kept = split_by_position(by_label["vanilla"], by_label[f"DRR {int(pruning * 100)} %"], pruning)
    bins = np.linspace(-4, 4, 201)
    total = pruned.size + kept.size
    density = lambda x, n: np.histogram(x, bins=bins)[0] / (n * np.diff(bins))
    d_van, d_pruned, d_kept = density(van, van.size), density(pruned, total), density(kept, total)
    ax.fill_between(bins[:-1], d_pruned, step="post", color=PRUNED_COLOR, alpha=0.35, linewidth=0)
    ax.step(bins[:-1], d_pruned, where="post", color=PRUNED_COLOR, linewidth=1.3,
            label=f"DRR {int(pruning * 100)} %, pruned positions ({100 * pruned.size / total:.0f} % of the weights; "
                  f"peak {d_pruned.max():.1f}, cut off)")
    ax.fill_between(bins[:-1], d_kept, step="post", color=KEPT_COLOR, alpha=0.35, linewidth=0)
    ax.step(bins[:-1], d_kept, where="post", color=KEPT_COLOR, linewidth=1.3,
            label=f"DRR {int(pruning * 100)} %, kept positions ({100 * kept.size / total:.0f} %; "
                  f"peak {d_kept.max():.1f}, cut off)")
    ax.step(bins[:-1], d_van, where="post", color=GRAY, linewidth=1.9, linestyle="--", label="vanilla, all positions")
    ax.set_ylim(0, 1.7 * d_van.max())
    ax.set_xlim(-4, 4)
    for edge in (-1, 1):
        ax.axvline(edge, color=INK_MUTED, linewidth=0.7, linestyle=(0, (2, 3)))
    ax.set_xlabel("w / pruning threshold of the layer   (dotted: ± threshold)")
    ax.set_ylabel(f"{network}\nDensity (zoomed)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "figures", "weight_distribution_drr"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    networks = ["DenseNet-121", "ResNet-18"]
    fig, axes = plt.subplots(len(networks), 3, figsize=(17.5, 7.6))
    for r, network in enumerate(networks):
        models = load(network)
        linear_panel(axes[r, 0], network, models)
        data = [(label, color, *weights(model)) for label, color, model in models]
        raw_bins = np.linspace(-9, 0, 181)                        # log10|w|
        rel_bins = np.linspace(0, 1, 101)
        ax_lin, ax_raw, ax_rel = axes[r]
        for label, color, raw, rel in data:
            style = dict(color=color, linewidth=1.9 if label == "vanilla" else 1.3,
                         linestyle="--" if label == "vanilla" else "-")
            density, _ = np.histogram(np.log10(np.abs(raw[raw != 0])), bins=raw_bins)
            density = density / (raw.size * np.diff(raw_bins))
            ax_raw.step(raw_bins[:-1], density, where="post", label=f"{label} (exactly 0: {100 * np.mean(raw == 0):.1f} %)",
                        **style)
            density, _ = np.histogram(rel, bins=rel_bins)
            ax_rel.step(rel_bins[:-1], density / (rel.size * np.diff(rel_bins)), where="post",
                        label=f"{label} (mean {rel.mean():.4f})", **style)
        ax_raw.set_ylabel("Density")
        ax_raw.set_xlabel("log10 |w|   (all Conv2d / Linear layers pooled)")
        ax_rel.set_xlabel("|w| / max|w| of the layer   (∝ conductance above g_min, naive mapping)")
        ax_rel.set_ylabel("Density (log)")
        ax_rel.set_yscale("log")
        ax_rel.set_xlim(0, 1)
        for ax in (ax_lin, ax_raw, ax_rel):
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.legend(fontsize=7 if ax is ax_lin else 7.5, frameon=False,
                      loc="upper right" if ax is ax_rel else "upper left")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        if r == 0:
            ax_lin.set_title("Linear scale, split by position (zoom)", fontsize=10, color=INK)
            ax_raw.set_title("Weight magnitude (log scale)", fontsize=10, color=INK)
            ax_rel.set_title("Weights relative to the layer maximum", fontsize=10, color=INK)
    fig.suptitle("Weight distribution before / after DRR (pruning + retraining without mask, fine-tuning lr = 1e-4)",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(f"{args.out}.png", dpi=200)
    print(f"saved {args.out}.png")


if __name__ == "__main__":
    main()
