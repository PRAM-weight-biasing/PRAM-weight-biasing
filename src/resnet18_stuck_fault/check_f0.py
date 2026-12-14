# -*- coding: utf-8 -*-
"""Stage 1 (PLAN.md): f = 0 of this folder against the stored results of resnet18_prog_noise, same seeds.

    cd src && python -m resnet18_stuck_fault.check_f0

Compares every (model, rep, time) present in both raw files. Exit code 1 if any accuracy differs by more than
TOL %p (the two runs use the same seeds; anything beyond GPU run-to-run noise means the fault code changed the
fault-free simulation).
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(os.path.dirname(HERE), "resnet18_prog_noise", "results", "raw")
NEW = os.path.join(HERE, "results", "stage1", "raw")
TOL = 0.1
KEYS = ["model", "rep", "Time (s)"]


def main():
    worst, n_files = 0.0, 0
    for new_path in sorted(glob.glob(os.path.join(NEW, "*_fault-none-0.csv"))):
        old_path = os.path.join(OLD, os.path.basename(new_path).replace("_fault-none-0", ""))
        if not os.path.exists(old_path):
            continue
        new = pd.read_csv(new_path, float_precision="round_trip")
        old = pd.read_csv(old_path, float_precision="round_trip")
        both = new.merge(old, on=KEYS, suffixes=("_new", "_old"))
        if both.empty:
            continue
        diff = (both.Accuracy_new - both.Accuracy_old).abs()
        n_files += 1
        worst = max(worst, diff.max())
        print(f"{os.path.basename(old_path)}\n   {len(both)} values ({both.rep.nunique()} reps, "
              f"{both.model.nunique()} models): identical {int((diff == 0).sum())}, max |diff| {diff.max():.3f} %p")
    if n_files == 0:
        print("nothing to compare")
        sys.exit(1)
    print(f"\n{'OK' if worst <= TOL else 'MISMATCH'}: max |diff| over {n_files} files = {worst:.3f} %p (tolerance {TOL})")
    sys.exit(0 if worst <= TOL else 1)


if __name__ == "__main__":
    main()
