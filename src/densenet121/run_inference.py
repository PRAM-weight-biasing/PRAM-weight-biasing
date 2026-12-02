# -*- coding: utf-8 -*-
"""Inference over time for DenseNet-121 (counterpart of src/main.py).

Run from src/:

    python -m densenet121.run_inference --stage 2
    python -m densenet121.run_inference --stage 3
    python -m densenet121.run_inference --models vanilla p0.6@1e-4 --mapping DCM pDCM66 --io nonideal

Stage presets (see PLAN.md):
    2 : vanilla + all DRR models | naive mapping                 | ideal + non-ideal IO
    3 : vanilla                  | naive / pDCM33 / pDCM66 / DCM | ideal + non-ideal IO

Non-ideal IO = DAC 7 bit / ADC 9 bit (--io-res). With several IO types, all models are run
for the first one (ideal) before the next one starts.

Results are stored per (mapping, condition) file and per model row, and anything already
stored is skipped, so the same command can be run again after an interruption.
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

# label -> (mapping_method, distortion_f).  pDCMxx keeps xx % of the DCM minor-device conductance.
MAPPINGS = {
    "naive": ("naive", 0.0),
    "DCM": ("DCM", 0.0),
    "pDCM66": ("DCM", 1 / 3),
    "pDCM33": ("DCM", 2 / 3),
}

# label -> io_list entry (True = ideal IO)
IO_TYPES = {"ideal": True, "nonideal": False}

STAGES = {
    2: dict(models=DenseNetLoader.all_specs(), mapping=["naive"], io=["ideal", "nonideal"]),
    3: dict(models=["vanilla"], mapping=["naive", "pDCM33", "pDCM66", "DCM"], io=["ideal", "nonideal"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=sorted(STAGES), help="preset; explicit options override it")
    parser.add_argument("--models", nargs="+", help="'vanilla' and/or 'p<pruning>@<lr>' (e.g. p0.6@1e-4)")
    parser.add_argument("--mapping", nargs="+", choices=list(MAPPINGS))
    parser.add_argument("--io", nargs="+", choices=list(IO_TYPES))
    parser.add_argument("--noise", type=float, nargs=3, default=[0, 0, 1], metavar=("PROG", "READ", "DRIFT"))
    parser.add_argument("--io-res", type=int, nargs=2, default=[7, 9], metavar=("DAC_BIT", "ADC_BIT"),
                        help="used for non-ideal IO only")
    parser.add_argument("--n-rep", type=int, default=10)
    parser.add_argument("--indexed-conv", action="store_true",
                        help="use aihwkit's indexed GPU convolution also for non-ideal IO. Only for comparison: "
                             "with aihwkit <= 1.0.0 its abs-max noise management is wrong and not reproducible "
                             "(PLAN.md, section 7). By default non-ideal IO uses explicit unfold (about 1.6x slower).")
    parser.add_argument("--results-dir", type=str, default=os.path.join(HERE, "results"))
    args = parser.parse_args()

    preset = STAGES.get(args.stage, {})
    models = args.models or preset.get("models")
    mappings = args.mapping or preset.get("mapping")
    io_types = args.io or preset.get("io")
    if not (models and mappings and io_types):
        parser.error("give --stage, or all of --models / --mapping / --io")

    myModule.start_timer()
    myModule.fix_seed()

    model_dict = DenseNetLoader.load_models(models)
    # [0, 0, 1] (ints) keeps the file names identical to the ResNet-18 ones
    noise = [int(x) if float(x).is_integer() else x for x in args.noise]

    print(
        f"\nmodels: {len(model_dict)} | mapping: {mappings} | io: {io_types} | noise: {noise} "
        f"| n_rep: {args.n_rep} "
        f"| non-ideal conv: {'aihwkit indexed (buggy)' if args.indexed_conv else 'unfold'} "
        f"| results: {args.results_dir}",
        flush=True,
    )

    for mapping in mappings:
        mapping_method, distortion_f = MAPPINGS[mapping]
        print(f"\n===== mapping: {mapping} (method={mapping_method}, distortion_f={distortion_f:.3f}) =====")

        inference_model = DenseNetInference(
            model_dict=model_dict,
            n_rep_hw=args.n_rep,
            mapping_method=mapping_method,
            gdc_list=[True],
            io_list=[IO_TYPES[io] for io in io_types],
            noise_list=[noise],
            g_list=[[0.1, 25]],
            # io_res / io_noise must be given even for ideal IO: InferenceModel._SetConfig
            # evaluates them before checking ideal_io (they are then ignored)
            io_res_list=[list(args.io_res)],
            io_noise_list=[[0.0, 0.0]],
            distortion_f=distortion_f,
            compensation_alpha="auto",
            results_dir=args.results_dir,
            conv_unfold=not args.indexed_conv,
        )
        inference_model.run()

    myModule.end_timer()


if __name__ == "__main__":
    main()
