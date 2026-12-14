# -*- coding: utf-8 -*-
"""Inference over time for ResNet-18 with stuck-at faults (PLAN.md).

Run from src/:

    python -m resnet18_stuck_fault.run_inference --noise 0 0 1 --fault high --levels 0 0.01 0.03 0.1 0.3 1 3
    python -m resnet18_stuck_fault.run_inference --noise 0 0 1 --fault low  --levels 0.1 0.3 1 3 10 20
    python -m resnet18_stuck_fault.run_inference --noise 0 0 1 --fault mix  --levels 0.1 0.3 1 3      # 1 : 1

--levels are percentages of stuck cells (0 = no fault; stored once, whatever --fault is).
--times 1 86400 2592000 31104000 runs 1 s, 1 day, 1 month, 1 year only (a results folder holds one set of times).
Defaults: Original, DRR-20/40/60/80% (lr 1e-4)  x  Naive + GDC, pDCM 33%, pDCM 66%, DCM; ideal IO; 10 reps.

The simulation is module.inference.InferenceModel; only the noise model is replaced by
resnet18_stuck_fault.noise_fault.FaultNoiseModel (TestNoiseModel + stuck cells). Bookkeeping is that of
densenet121.inference_dn.DenseNetInference: every repetition is stored as soon as it finishes
(results/raw/*.csv) and stored repetitions are skipped.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import module.myModule as myModule  # noqa: E402
from densenet121.inference_dn import DenseNetInference  # noqa: E402
from resnet18_prog_noise.run_inference import MAPPINGS, MODELS, load_models  # noqa: E402
from resnet18_stuck_fault.noise_fault import FaultNoiseModel, new_token  # noqa: E402

FAULTS = ("low", "high", "mix")


def fault_fractions(kind: str, percent: float):
    """(f_low, f_high) as fractions of the cells."""
    f = percent / 100.0
    return {"low": (f, 0.0), "high": (0.0, f), "mix": (f / 2, f / 2)}[kind]


class FaultInference(DenseNetInference):

    def __init__(self, *args, fault_kind: str = "low", fault_percent: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.fault_kind = fault_kind
        self.fault_percent = float(fault_percent)
        self._fault_seed = 42
        self._token = 0

    def HWinference(self, condition, reps=None):
        if reps is None:
            reps = range(self.n_rep_hw)
        t_inferences, rep_results = list(self.t_inferences), []
        for rep in reps:
            self._fault_seed = 42 + rep          # fault positions follow the seed of the repetition
            self._token = new_token()            # numbering of the tiles restarts for every analog model
            _, res = super().HWinference(condition, reps=[rep])
            rep_results.extend(res)
        return t_inferences, rep_results

    def _SetConfig(self, *args, **kwargs):
        rpu_config = super()._SetConfig(*args, **kwargs)
        f_low, f_high = fault_fractions(self.fault_kind, self.fault_percent)
        rpu_config.noise_model = FaultNoiseModel.from_noise_model(
            rpu_config.noise_model, f_low=f_low, f_high=f_high, fault_seed=self._fault_seed, token=self._token)
        return rpu_config

    def result_basename(self, condition) -> str:
        tag = "none-0" if self.fault_percent == 0 else f"{self.fault_kind}-{self.fault_percent:g}"
        return super().result_basename(condition) + f"_fault-{tag}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noise", type=float, nargs=3, required=True, metavar=("PROG", "READ", "DRIFT"))
    parser.add_argument("--fault", choices=FAULTS, required=True)
    parser.add_argument("--levels", type=float, nargs="+", required=True, help="stuck cells in percent")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--mapping", nargs="+", choices=list(MAPPINGS), default=list(MAPPINGS))
    parser.add_argument("--n-rep", type=int, default=10)
    parser.add_argument("--times", type=float, nargs="+", default=None, metavar="SEC",
                        help="inference time points in seconds (default: the 9 points of DenseNetInference). "
                             "The random seed is reset at every time point, so a time point gives the same "
                             "accuracy whichever other points are run")
    parser.add_argument("--results-dir", type=str, default=os.path.join(HERE, "results"))
    args = parser.parse_args()

    myModule.start_timer()
    myModule.fix_seed()

    model_dict = load_models(args.models)
    # [0, 0, 1] (ints) keeps the file names in the format of the existing ResNet-18 ones
    noise = [int(x) if float(x).is_integer() else x for x in args.noise]

    print(f"\nmodels: {list(model_dict)} | mapping: {args.mapping} | noise: {noise} | fault: {args.fault} "
          f"{args.levels} % | n_rep: {args.n_rep} | ideal IO | results: {args.results_dir}", flush=True)

    times = None if args.times is None else [int(t) if float(t).is_integer() else t for t in args.times]
    if times is not None:
        print(f"time points (s): {times}", flush=True)

    for mapping in args.mapping:
        mapping_method, distortion_f = MAPPINGS[mapping]
        for percent in args.levels:
            print(f"\n===== mapping: {mapping} (method={mapping_method}, distortion_f={distortion_f:.3f})"
                  f" | fault: {args.fault} {percent:g} % =====")
            inference = FaultInference(
                model_dict=model_dict,
                n_rep_hw=args.n_rep,
                mapping_method=mapping_method,
                gdc_list=[True],
                io_list=[True],                 # ideal IO
                noise_list=[noise],
                g_list=[[0.1, 25]],
                # must be given even for ideal IO: InferenceModel._SetConfig evaluates them before checking ideal_io
                io_res_list=[[7, 9]],
                io_noise_list=[[0.0, 0.0]],
                distortion_f=distortion_f,
                compensation_alpha="auto",      # naive: GDC, DCM family: fixed alpha
                results_dir=args.results_dir,
                fault_kind=args.fault,
                fault_percent=percent,
            )
            if times is not None:
                inference.t_inferences = times
            inference.run()

    myModule.end_timer()


if __name__ == "__main__":
    main()
