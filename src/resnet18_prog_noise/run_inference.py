# -*- coding: utf-8 -*-
"""Inference over time for ResNet-18 under a given [prog, read, drift] noise condition (PLAN.md, stages 2-4).

Run from src/:

    python -m resnet18_prog_noise.run_inference --noise 0.25 0 1
    python -m resnet18_prog_noise.run_inference --noise 0.25 1 1 --n-rep 10
    python -m resnet18_prog_noise.run_inference --noise 0 0.5 1 --models original --mapping naive DCM
    python -m resnet18_prog_noise.run_inference --noise 1 0 1 --models drr20 drr60 drr80 --mapping naive DCM   # stage 4

Defaults are the six methods of Fig. S7: Original, DRR-40% (lr 1e-4)  x  Naive + GDC, pDCM 66%, DCM; ideal IO.

The simulation is module.inference.InferenceModel unchanged. densenet121.inference_dn.DenseNetInference is
used only for its bookkeeping (it does not depend on the network): results go to this folder, every repetition
is stored as soon as it finishes (results/raw/*.csv) and stored repetitions are skipped, so a run can be
interrupted, restarted, or extended (e.g. --n-rep 30 runs only reps 10..29).
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import module.myModule as myModule  # noqa: E402
from densenet121.inference_dn import DenseNetInference  # noqa: E402
from module.model_loader import ModelLoader  # noqa: E402

# label -> (mapping_method, distortion_f).  pDCMxx keeps xx % of the DCM minor-device conductance.
MAPPINGS = {
    "naive": ("naive", 0.0),
    "pDCM33": ("DCM", 2 / 3),
    "pDCM66": ("DCM", 1 / 3),
    "DCM": ("DCM", 0.0),
}

# label -> (name in the result files, checkpoint relative to model/pruned; None = pretrained vanilla)
# names are the ones of module.model_loader.ModelLoader
MODELS = {
    "original": ("vanilla-Resnet18", None),
    "drr20": ("Resnet18_p0.2", "Resnet18_p0.2/FT_0.0001_50/best_model_param.pth"),
    "drr40": ("Resnet18_p0.4", "Resnet18_p0.4/FT_0.0001_50/best_model_param.pth"),
    "drr60": ("Resnet18_p0.6", "Resnet18_p0.6/FT_0.0001_50/best_model_param.pth"),
    "drr80": ("Resnet18_p0.8", "Resnet18_p0.8/FT_0.0001_50/best_model_param.pth"),
}


def load_models(labels: list) -> dict:
    model_dict = {}
    for label in labels:
        name, ckpt = MODELS[label]
        if ckpt is None:
            model = ModelLoader.get_resnet18_model(pretrained=True)
        else:
            model = ModelLoader.get_resnet18_model(pretrained=False)
            path = os.path.join(REPO_DIR, "model", "pruned", ckpt)
            model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        model_dict[name] = model
        print(f" Model loaded : {name}" + ("" if ckpt is None else f"  ({ckpt})"))
    return model_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noise", type=float, nargs=3, required=True, metavar=("PROG", "READ", "DRIFT"))
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["original", "drr40"])
    parser.add_argument("--mapping", nargs="+", choices=list(MAPPINGS), default=["naive", "pDCM66", "DCM"])
    parser.add_argument("--n-rep", type=int, default=10)
    parser.add_argument("--results-dir", type=str, default=os.path.join(HERE, "results"))
    args = parser.parse_args()

    myModule.start_timer()
    myModule.fix_seed()

    model_dict = load_models(args.models)
    # [0, 0, 1] (ints) keeps the file names identical to the existing ResNet-18 ones
    noise = [int(x) if float(x).is_integer() else x for x in args.noise]

    print(f"\nmodels: {list(model_dict)} | mapping: {args.mapping} | noise: {noise} | n_rep: {args.n_rep} "
          f"| ideal IO | results: {args.results_dir}", flush=True)

    for mapping in args.mapping:
        mapping_method, distortion_f = MAPPINGS[mapping]
        print(f"\n===== mapping: {mapping} (method={mapping_method}, distortion_f={distortion_f:.3f}) =====")

        inference_model = DenseNetInference(
            model_dict=model_dict,
            n_rep_hw=args.n_rep,
            mapping_method=mapping_method,
            gdc_list=[True],
            io_list=[True],                 # ideal IO, as in Fig. S7
            noise_list=[noise],
            g_list=[[0.1, 25]],
            # must be given even for ideal IO: InferenceModel._SetConfig evaluates them before checking ideal_io
            io_res_list=[[7, 9]],
            io_noise_list=[[0.0, 0.0]],
            distortion_f=distortion_f,
            compensation_alpha="auto",      # naive: GDC, DCM family: fixed alpha
            results_dir=args.results_dir,
        )
        inference_model.run()

    myModule.end_timer()


if __name__ == "__main__":
    main()
