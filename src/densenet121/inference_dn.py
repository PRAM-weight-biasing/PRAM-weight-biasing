# -*- coding: utf-8 -*-
"""InferenceModel for the DenseNet-121 experiment.

Everything that defines the simulation (noise model, conductance converter, GDC / alpha override,
IO parameters, seeds, time points) is the same as in module.inference.InferenceModel.
Only the bookkeeping differs:

  * results go to src/densenet121/results/ instead of ../results/, where the same file names
    are already used by the ResNet-18 results
  * every repetition is stored as soon as it finishes (results/raw/*.csv), and repetitions
    already stored are skipped. So a sweep can be interrupted and restarted, and the number of
    repetitions can be raised later (e.g. 10 -> 30): only the missing ones are run.
    This is possible because a repetition depends only on its own seed (42 + rep).
  * mean / std (results/*.xlsx) are recomputed from all stored repetitions

HWinference is a copy of InferenceModel.HWinference: the original hard-codes
`range(self.n_rep_hw)` and the time points, so neither can be changed from outside.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

import module.myModule as myModule  # noqa: E402
from module.inference import InferenceCondition, InferenceModel  # noqa: E402


class DenseNetInference(InferenceModel):

    columns = ["model", "Time (s)", "Mean Accuracy", "Std Accuracy"]  # same as the ResNet-18 result files
    raw_columns = ["model", "rep", "seed", "Time (s)", "Accuracy"]

    # same time points as InferenceModel.HWinference
    t_inferences = [
        1,                         # 1 sec
        60,                        # 1 min
        100,
        60 * 60,                   # 1 hour
        24 * 60 * 60,              # 1 day
        30 * 24 * 60 * 60,         # 1 month
        12 * 30 * 24 * 60 * 60,    # 1 year
        36 * 30 * 24 * 60 * 60,    # 3 year
        1e9,
    ]

    def __init__(self, *args, results_dir: str = None, conv_unfold: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.results_dir = results_dir or os.path.join(HERE, "results")
        # True  : with non-ideal IO, analog convolutions use explicit unfold instead of aihwkit's
        #         indexed GPU path. The indexed path of aihwkit <= 1.0.0 computes the abs-max
        #         noise-management scale wrongly (and differently on every call) for some patches
        #         (see PLAN.md, section 7). Ideal IO does not use noise management and is left as is.
        # False : aihwkit default everywhere, as used for the ResNet-18 results.
        self.conv_unfold = conv_unfold

    def ConvertModel(self, condition: InferenceCondition):
        analog_model = super().ConvertModel(condition)
        if self.conv_unfold and not condition.ideal_io:
            from aihwkit.nn.modules.conv import _AnalogConvNd
            for module in analog_model.modules():
                if isinstance(module, _AnalogConvNd):
                    module.use_indexed = False
        return analog_model

    # ------------------------------------------------------------------
    # simulation (copy of InferenceModel.HWinference + choice of repetitions)
    # ------------------------------------------------------------------
    def HWinference(self, condition: InferenceCondition, reps=None) -> list:
        """Inference accuracy in hw (simulator) for the given repetition indices.

        reps=None runs range(self.n_rep_hw), i.e. exactly what the original does.
        """
        if reps is None:
            reps = range(self.n_rep_hw)

        rep_results = []  # Store results for each repetition
        t_inferences = list(self.t_inferences)

        for rep in reps:

            # Set different seed for each repetition
            current_seed = 42 + rep
            myModule.fix_seed(current_seed)

            analog_model = self.ConvertModel(condition)

            analog_model.to(self.device)
            analog_model.eval()

            # Inference with different time points
            results = []
            for t_id, t in enumerate(t_inferences):

                # fix seed for reproducibility when applying the gaussian noise
                torch.manual_seed(current_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(current_seed)

                # inference
                analog_model.drift_analog_weights(t)

                # change the amplification (drift compensation) factor
                tau = 1 + t / 20         # (t0+t)/t0
                nu_drift = 0.024282      # nu_min for applying DCM
                manual_alpha = tau ** nu_drift

                if self.compensation_alpha == 'auto':
                    if self.mapping_method != "naive":
                        for tile in analog_model.analog_tiles():
                            tile.alpha = torch.tensor(manual_alpha, device=tile.alpha.device)

                elif self.compensation_alpha == 'LRS':
                    # Use the user-defined alpha value
                    for tile in analog_model.analog_tiles():
                        tile.alpha = torch.tensor(manual_alpha, device=tile.alpha.device)

                if self.adabs.enable:
                    self.apply_adabs(analog_model, current_seed + t_id)

                _, test_accuracy = self.get_eval_function()(analog_model, self.testloader)
                results.append([t, test_accuracy])

            rep_results.append(results)

            myModule.clear_memory()

        return t_inferences, rep_results

    # ------------------------------------------------------------------
    # bookkeeping
    # ------------------------------------------------------------------
    def result_basename(self, condition: InferenceCondition) -> str:
        """Same naming scheme as InferenceModel.run_one_condition."""
        io_res_tag = f"_io-res-{condition.io_res_bits}"
        adabs_tag = f"_adabs-{self.adabs.enable}"
        irdrop_tag = f"_irdrop-{condition.use_irdrop}"
        if condition.use_irdrop:
            irdrop_tag += f"_gratio-{condition.ir_drop_g_ratio:g}"
        distortion_tag = ""
        if self.distortion_f is not None:
            distortion_tag = f"_distortion-{self.distortion_f:.1f}"
        return (
            f"results_{self.mapping_method}"
            f"_gdc-{condition.gdc}"
            f"_io-{condition.ideal_io}"
            f"_noise-{condition.noise}"
            f"{io_res_tag}{distortion_tag}{adabs_tag}{irdrop_tag}"
        )

    def _stats(self, raw: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """mean / std (population std, as np.std in InferenceModel.acc_over_time) over all stored reps."""
        sub = raw[raw["model"] == model_name]
        rows = []
        for t in self.t_inferences:
            acc = sub.loc[sub["Time (s)"] == float(t), "Accuracy"].to_numpy()
            rows.append([model_name, t, np.mean(acc), np.std(acc)])
        return pd.DataFrame(rows, columns=self.columns)

    def run_one_condition(self, condition: InferenceCondition):
        raw_dir = os.path.join(self.results_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        base = self.result_basename(condition)
        xlsx_path = os.path.join(self.results_dir, base + ".xlsx")
        raw_path = os.path.join(raw_dir, base + ".csv")

        if os.path.exists(raw_path):
            # round_trip: the default parser can be off by one ulp from the stored value
            raw = pd.read_csv(raw_path, float_precision="round_trip")
        else:
            raw = pd.DataFrame(columns=self.raw_columns)
        raw["Time (s)"] = raw["Time (s)"].astype(float)

        if os.path.exists(xlsx_path):
            summary = pd.read_excel(xlsx_path, engine="openpyxl")
        else:
            summary = pd.DataFrame(columns=self.columns)

        for model_name, model in self.model_dict.items():
            stored = raw[raw["model"] == model_name]
            stored_reps = sorted(int(r) for r in stored["rep"].unique())
            todo = [rep for rep in range(self.n_rep_hw) if rep not in stored_reps]

            if stored_reps:
                # a file holds one set of time points; mixing them would mix statistics
                stored_times = sorted(stored["Time (s)"].unique())
                if stored_times != sorted(float(t) for t in self.t_inferences):
                    raise ValueError(
                        f"{raw_path} holds other time points for {model_name}: {stored_times}. "
                        "Use another --results-dir."
                    )
            if not todo:
                print(f"\n[Model: {model_name}] {len(stored_reps)} reps stored -> skip")
                continue

            print(f"\n[Model: {model_name}] reps stored: {len(stored_reps)}, to run: {len(todo)}"
                  f" (rep {todo[0]}..{todo[-1]})", flush=True)
            start = time.time()
            self.model = model
            self.model_name = model_name

            # same sequence as InferenceModel.sim_iter
            self.SWinference()
            for rep in todo:
                rep_start = time.time()
                _, rep_results = self.HWinference(condition, reps=[rep])
                new = pd.DataFrame(
                    [[model_name, rep, 42 + rep, float(t), acc] for t, acc in rep_results[0]],
                    columns=self.raw_columns,
                )
                # stored after every repetition: an interruption loses at most one
                new.to_csv(raw_path, mode="a", header=not os.path.exists(raw_path), index=False)
                raw = new if raw.empty else pd.concat([raw, new], ignore_index=True)
                print(f"  rep {rep} (seed {42 + rep}): "
                      + " ".join(f"{acc:.2f}" for _, acc in rep_results[0])
                      + f"  ({time.time() - rep_start:.0f}s)", flush=True)
            myModule.clear_memory()

            # mean / std over all stored reps of this model, rewritten after every model
            stats = self._stats(raw, model_name)
            summary = summary[summary["model"] != model_name]
            summary = stats if summary.empty else pd.concat([summary, stats], ignore_index=True)
            summary.to_excel(xlsx_path, index=False, engine="openpyxl")

            n_total = raw.loc[raw["model"] == model_name, "rep"].nunique()
            for _, row in stats.iterrows():
                print(f"Time {row['Time (s)']}s - Mean: {row['Mean Accuracy']:.2f}%, Std: {row['Std Accuracy']:.2f}%")
            print(f"Saved: {xlsx_path}  (n_rep = {n_total}, {(time.time() - start) / 60:.1f} min)", flush=True)
