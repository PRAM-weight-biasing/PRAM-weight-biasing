# -*- coding: utf-8 -*-
"""Stage 7: extra runs needed to redraw the paper's ResNet-18 figures for DenseNet-121.

All runs use the 9 time points and, for non-ideal IO, DAC 7 / ADC 9 bit, like stages 2-5, and are
stored in the same results folder (repetitions already stored are skipped).

    cd src && python -m densenet121.run_stage7 --part A B            # all parts, in this order
    cd src && python -m densenet121.run_stage7 --part A --dry        # only list what would run

    A    naive mapping with the fixed alpha (as the DCM family), drift noise 0, ideal IO
         -> the "Naive (pDCM 0%)" curve of the DCM figure and the dashed curve of the DRR figure
    B    DRR p0.2 / p0.6 / p0.8, naive + GDC, ideal IO, drift noise x in {0, 0.25, 0.5, 1.5}
         -> DRR accuracy vs. drift noise variation (vanilla, p0.4 and x = 1 exist from stages 2 and 5)
    ADC  vanilla + 4 DRR models, naive + GDC, ADC 7 and 8 bit, drift noise 1
         -> accuracy vs. output resolution. Not part of the default sequence (not requested).
    C, D empty. The hybrid runs of the former part D (DCM+DRR, pDCM66+DRR at every drift noise) are now
         part of stage 5 (run_inference), which covers DRR p0.4 with all four mappings.

Drift noise 0 has no random term, so it is run with 2 repetitions only.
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
from densenet121.model_loader_dn import DenseNetLoader  # noqa: E402
from densenet121.run_inference import MAPPINGS  # noqa: E402

ALL_TIMES = list(DenseNetInference.t_inferences)
N_REP = 10
NOISE_SPLIT = [0.25, 0.5, 1.5, 0]                   # x = 1 is added where it does not exist yet


class Stage7Inference(DenseNetInference):
    """DenseNetInference with a selectable time-point list and a file-name tag."""

    def __init__(self, *args, t_inferences=None, tag: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        if t_inferences is not None:
            self.t_inferences = list(t_inferences)
        self.tag = tag

    def result_basename(self, condition) -> str:
        return super().result_basename(condition) + self.tag


def job(models, mapping, ideal_io, drift_noise, io_res=(7, 9), times=ALL_TIMES, alpha="auto", tag=""):
    x = int(drift_noise) if float(drift_noise).is_integer() else drift_noise
    return dict(models=list(models), mapping=mapping, ideal_io=ideal_io, noise=[0, 0, x], io_res=list(io_res),
                times=list(times), alpha=alpha, tag=tag, n_rep=2 if x == 0 else N_REP)


def build_jobs(part: str) -> list:
    drr_all = [f"p{p}@1e-4" for p in (0.2, 0.4, 0.6, 0.8)]
    if part == "A":
        # compensation_alpha='LRS' applies the fixed alpha (1+t/20)^0.024282 to every mapping, also naive
        return [job(["vanilla"], "naive", True, 0, alpha="LRS", tag="_alpha-fixed")]
    if part == "B":
        return [job(["p0.2@1e-4", "p0.6@1e-4", "p0.8@1e-4"], "naive", True, x) for x in NOISE_SPLIT]
    if part in ("C", "D"):
        return []
    if part == "ADC":
        return [job(["vanilla"] + drr_all, "naive", False, 1, io_res=(7, adc)) for adc in (7, 8)]
    raise ValueError(part)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", nargs="+", choices=["A", "B", "C", "D", "ADC"], required=True)
    parser.add_argument("--results-dir", type=str, default=os.path.join(HERE, "results"))
    parser.add_argument("--dry", action="store_true", help="list the runs without executing them")
    args = parser.parse_args()

    jobs = [(part, j) for part in args.part for j in build_jobs(part)]
    for part, j in jobs:
        print(f"[{part}] models={j['models']} mapping={j['mapping']} ideal_io={j['ideal_io']} noise={j['noise']} "
              f"io_res={j['io_res']} times={len(j['times'])} alpha={j['alpha']} n_rep={j['n_rep']}")
    if args.dry or not jobs:
        return

    myModule.start_timer()
    myModule.fix_seed()
    specs = sorted({m for _, j in jobs for m in j["models"]})
    loaded = DenseNetLoader.load_models(specs)
    by_spec = {spec: (DenseNetLoader.model_name(spec), loaded[DenseNetLoader.model_name(spec)]) for spec in specs}

    for part, j in jobs:
        mapping_method, distortion_f = MAPPINGS[j["mapping"]]
        print(f"\n===== part {part}: {j['mapping']} | models {j['models']} | noise {j['noise']} | "
              f"io_res {j['io_res']} | ideal_io {j['ideal_io']} | alpha {j['alpha']} =====", flush=True)
        inference_model = Stage7Inference(
            model_dict={by_spec[s][0]: by_spec[s][1] for s in j["models"]},
            n_rep_hw=j["n_rep"],
            mapping_method=mapping_method,
            gdc_list=[True],
            io_list=[j["ideal_io"]],
            noise_list=[j["noise"]],
            g_list=[[0.1, 25]],
            io_res_list=[j["io_res"]],
            io_noise_list=[[0.0, 0.0]],
            distortion_f=distortion_f,
            compensation_alpha=j["alpha"],
            results_dir=args.results_dir,
            conv_unfold=True,
            t_inferences=j["times"],
            tag=j["tag"],
        )
        inference_model.run()

    myModule.end_timer()


if __name__ == "__main__":
    main()
