# -*- coding: utf-8 -*-
"""Stage 6: array proxy energy (array only, software activations, conductances at t = 0).

    cd src && python -m densenet121.run_power                       # DenseNet-121 -> results/power/array_energy.csv
    cd src && python -m densenet121.run_power --network resnet18    # reference   -> results/power/array_energy_resnet18.csv

Energy of one layer = V_read^2 * t_max * sum_j (pulse fraction of input line j) * (sum over rows of G+ and G-),
i.e. pulse-width encoded inputs, as in module/get_power.py (version of 2026-05-08). Weights are converted with
the converters of module.g_converter (naive = singlepair; pDCM33 / pDCM66 / DCM = mapped, 1-month profile).

Two input scales are computed in one pass:

    batchmax   pulse fraction = |x| / (largest |x| of the layer input in the batch)
               -> identical to module.get_power.analyze_array_energy with percentile 100
                  (checked: same value to 6 digits for ResNet-18 and DenseNet-121)
    vectormax  pulse fraction = |x| / (largest |x| of the input vector: one conv patch / one sample of a linear layer)
               -> the scaling the inference simulation applies (aihwkit noise management ABS_MAX)

Differences from analyze_array_energy, none of which changes the batchmax energy:
  * no torch.quantile, so there is no 16.7 M element limit and the batch can be 200 as for ResNet-18
    (batchmax depends on the batch size, so the batch must be the same for both networks);
  * MACs are the true count (the original omits the batch size for conv and the output size for linear);
  * G is in uS, so the energy unit is uJ (the original labels it J).
"""
import argparse
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import Conv2d, Linear

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import module.myModule as myModule  # noqa: E402
from module.get_power import _build_converter, _weight_matrix_from_module  # noqa: E402

# label -> converter config (as in main_power.py)
MAPPINGS = {
    "naive": dict(converter="singlepair"),
    "pDCM33": dict(converter="mapped", profile="1month", distortion_f=2 / 3),
    "pDCM66": dict(converter="mapped", profile="1month", distortion_f=1 / 3),
    "DCM": dict(converter="mapped", profile="1month", distortion_f=0.0),
}
V_READ, T_MAX_NS, G_MAX, G_MIN = 0.2, 10.0, 25.0, 0.1
SCALES = ("batchmax", "vectormax")


def column_conductance(model, device):
    """{mapping: {layer: sum over rows of G+ and G- per input line (uS)}}"""
    out = {}
    for mapping, converter_cfg in MAPPINGS.items():
        converter = _build_converter(dict(g_max=G_MAX, g_min=G_MIN, **converter_cfg))
        out[mapping] = {}
        for name, module in model.named_modules():
            if isinstance(module, (Conv2d, Linear)):
                g_plus, g_minus = converter.convert_to_conductances(_weight_matrix_from_module(module, device))[0]
                out[mapping][name] = (g_plus.sum(dim=0) + g_minus.sum(dim=0)).double()
    return out


@torch.no_grad()
def array_energy(model, loader, device, chunk=25):
    """rows (one per mapping) with the energy for both input scales, in uJ over all images of the loader."""
    model = model.to(device).eval()
    g_cols = column_conductance(model, device)
    energy = {mapping: {scale: 0.0 for scale in SCALES} for mapping in MAPPINGS}
    stat = dict(macs=0, elements=0, **{f"pulse_{scale}": 0.0 for scale in SCALES})
    unit = V_READ ** 2 * T_MAX_NS * 1e-9

    def make_hook(name):
        def hook(module, inputs, _output):
            x = inputs[0].detach()
            batch_max = x.abs().max().item() or 1.0
            for start in range(0, x.shape[0], chunk):          # in chunks only to bound the memory
                part = x[start:start + chunk]
                if isinstance(module, Conv2d):
                    vectors = F.unfold(part, module.kernel_size, dilation=module.dilation, padding=module.padding,
                                       stride=module.stride).abs()
                    vectors = vectors.transpose(1, 2).reshape(-1, vectors.shape[1])      # [patches, input lines]
                    stat["macs"] += vectors.shape[0] * vectors.shape[1] * module.out_channels
                else:
                    vectors = part.abs()                                                  # [samples, input lines]
                    stat["macs"] += vectors.shape[0] * vectors.shape[1] * module.out_features
                vector_max = vectors.amax(dim=1, keepdim=True)
                pulse = {
                    "batchmax": (vectors / batch_max).double().sum(dim=0),
                    "vectormax": torch.where(vector_max > 0, vectors / vector_max.clamp(min=1e-30),
                                             torch.zeros_like(vectors)).double().sum(dim=0),
                }
                stat["elements"] += vectors.numel()
                for scale in SCALES:
                    stat[f"pulse_{scale}"] += pulse[scale].sum().item()
                    for mapping in MAPPINGS:
                        energy[mapping][scale] += (pulse[scale] * g_cols[mapping][name]).sum().item() * unit
        return hook

    hooks = [module.register_forward_hook(make_hook(name)) for name, module in model.named_modules()
             if isinstance(module, (Conv2d, Linear))]
    n_images = 0
    for images, _ in loader:
        model(images.to(device))
        n_images += images.shape[0]
    for hook in hooks:
        hook.remove()

    rows = []
    for mapping in MAPPINGS:
        rows.append(dict(mapping=mapping, n_images=n_images, MACs=stat["macs"],
                         G_sum_uS=sum(g.sum().item() for g in g_cols[mapping].values()),
                         mean_pulse_batchmax=stat["pulse_batchmax"] / stat["elements"],
                         mean_pulse_vectormax=stat["pulse_vectormax"] / stat["elements"],
                         energy_batchmax_uJ=energy[mapping]["batchmax"],
                         energy_vectormax_uJ=energy[mapping]["vectormax"]))
    return rows


def load_models(network):
    """(ordered {name: model}, name of the vanilla model)"""
    if network == "densenet121":
        from densenet121.model_loader_dn import DenseNetLoader
        specs = ["vanilla"] + [f"p{p}@1e-4" for p in (0.2, 0.4, 0.6, 0.8)]
        control = "p0.0@1e-4"          # retraining without pruning (same recipe); included once it has been trained
        if os.path.exists(os.path.join(DenseNetLoader.run_folder(control), "done.json")):
            specs.insert(1, control)
        return DenseNetLoader.load_models(specs), DenseNetLoader.vanilla_name
    from module.model_loader import ModelLoader           # ResNet-18: vanilla + DRR (fine-tuning lr 1e-4)
    return ModelLoader.load_models('2'), "vanilla-Resnet18"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", choices=["densenet121", "resnet18"], default="densenet121")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=200, help="batchmax depends on it; ResNet-18 used 200")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N test images (smoke test)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or os.path.join(HERE, "results", "power", "array_energy.csv" if args.network == "densenet121"
                                   else "array_energy_resnet18.csv")

    myModule.fix_seed()
    _, testloader = myModule.set_dataloader(data_type="cifar10")
    dataset = testloader.dataset
    if args.limit:
        dataset = torch.utils.data.Subset(dataset, range(args.limit))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model_dict, vanilla = load_models(args.network)
    rows = []
    for model_name, model in model_dict.items():
        for row in array_energy(model, loader, args.device):
            rows.append(dict(model=model_name, batch_size=args.batch_size, **row))
            print(f"{model_name:28s} {row['mapping']:7s} batchmax {row['energy_batchmax_uJ']:10.4f} uJ   "
                  f"vectormax {row['energy_vectormax_uJ']:10.4f} uJ", flush=True)
        model.to("cpu")

    df = pd.DataFrame(rows)
    base = df[(df["model"] == vanilla) & (df["mapping"] == "naive")].iloc[0]
    for scale in SCALES:
        df[f"relative_{scale}"] = df[f"energy_{scale}_uJ"] / base[f"energy_{scale}_uJ"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["model", "mapping", "relative_batchmax", "relative_vectormax"]].to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
