"""Collect all DenseNet-121 results into two csv files (one row per condition).

    cd src && python -m densenet121.export_csv

results/summary_accuracy.csv   mean / std / number of repetitions per (model, mapping, IO, drift noise, time),
                               from every per-repetition file in results/raw and results/stage7/raw (all stages,
                               incl. the extra runs; the stage7 folder holds runs with fewer time points).
                               std is the population std (ddof = 0), as drawn in the figures.
results/summary_power.csv      array proxy energy per (model, mapping), from results/power/array_energy.csv.
                               Only the condition used for ResNet-18 in the paper: input scale = batch max,
                               batch 200, 10,000 test images (the per-vector-max values stay in array_energy.csv).
"""
import argparse
import glob
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

FILE = re.compile(r"results_(?P<method>naive|DCM)_gdc-True_io-(?P<ideal>True|False)_noise-\[0, 0, (?P<noise>[\d.]+)\]"
                  r"_io-res-\[(?P<dac>\d+), (?P<adc>\d+)\]_distortion-(?P<distortion>[\d.]+)_adabs-False_irdrop-False"
                  r"(?P<tag>_alpha-fixed)?\.csv$")
MODEL = re.compile(r"Densenet121_p(?P<pruning>[\d.]+)_lr(?P<lr>[\d.e-]+)$")
DCM_LABEL = {"0.0": "DCM", "0.3": "pDCM66", "0.7": "pDCM33"}          # distortion tag of the file name
TIME_LABEL = {1.0: "1 s", 60.0: "1 min", 100.0: "100 s", 3600.0: "1 h", 86400.0: "1 day", 2592000.0: "1 month",
              31104000.0: "1 year", 93312000.0: "3 years", 1e9: "1e9 s"}


def model_columns(name):
    """(model type, pruning ratio, fine-tuning lr)"""
    m = MODEL.search(name)
    if m is None:
        return "vanilla", None, None
    pruning = float(m.group("pruning"))
    return ("retraining only" if pruning == 0 else "DRR"), pruning, float(m.group("lr"))


def accuracy(results_dir):
    frames = []
    paths = [p for sub in ("raw", os.path.join("stage7", "raw"))
             for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(results_dir, sub)), "results_*.csv")))]
    for path in paths:
        m = FILE.search(os.path.basename(path))
        if m is None:
            print(f"skipped (name not recognised): {os.path.basename(path)}")
            continue
        naive = m.group("method") == "naive"
        stats = pd.read_csv(path).groupby(["model", "Time (s)"])["Accuracy"].agg(
            mean_accuracy="mean", std_accuracy=lambda v: v.std(ddof=0), n_reps="count").reset_index()
        stats["mapping"] = "naive" if naive else DCM_LABEL[m.group("distortion")]
        stats["drift_compensation"] = "GDC" if naive and not m.group("tag") else "fixed alpha"
        stats["io"] = "ideal" if m.group("ideal") == "True" else f"DAC {m.group('dac')} / ADC {m.group('adc')} bit"
        stats["drift_noise"] = float(m.group("noise"))
        frames.append(stats)
    df = pd.concat(frames, ignore_index=True)
    df[["model_type", "pruning", "finetune_lr"]] = [model_columns(name) for name in df["model"]]
    df["time_label"] = df["Time (s)"].map(TIME_LABEL)
    df = df.rename(columns={"Time (s)": "time_s"})
    df["mapping"] = pd.Categorical(df["mapping"], ["naive", "pDCM33", "pDCM66", "DCM"])
    df["model_type"] = pd.Categorical(df["model_type"], ["vanilla", "retraining only", "DRR"])
    df = df.sort_values(["io", "drift_noise", "mapping", "drift_compensation", "model_type", "finetune_lr", "pruning",
                         "time_s"], ascending=[False, True, True, False, True, False, True, True])
    return df[["model", "model_type", "pruning", "finetune_lr", "mapping", "drift_compensation", "io", "drift_noise",
               "time_s", "time_label", "mean_accuracy", "std_accuracy", "n_reps"]]


def power(results_dir):
    df = pd.read_csv(os.path.join(results_dir, "power", "array_energy.csv"))
    df[["model_type", "pruning", "finetune_lr"]] = [model_columns(name) for name in df["model"]]
    df["input_scale"] = "batch max"
    df = df.rename(columns={"energy_batchmax_uJ": "energy_uJ", "relative_batchmax": "relative_to_vanilla_naive",
                            "mean_pulse_batchmax": "mean_pulse_fraction"})
    return df[["model", "model_type", "pruning", "finetune_lr", "mapping", "input_scale", "batch_size", "n_images",
               "MACs", "G_sum_uS", "mean_pulse_fraction", "energy_uJ", "relative_to_vanilla_naive"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    for name, df in (("summary_accuracy.csv", accuracy(args.results_dir)), ("summary_power.csv", power(args.results_dir))):
        out = os.path.join(args.results_dir, name)
        df.to_csv(out, index=False)
        print(f"saved {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
