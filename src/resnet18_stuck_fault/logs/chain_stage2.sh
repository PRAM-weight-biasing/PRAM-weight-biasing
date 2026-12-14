#!/bin/bash
# Stage 2 (PLAN.md): 4 models x 4 mappings, SA-high / SA-low, noise [0,0,0] and [1,1,1], 10 reps,
# time points 1 s, 1 day, 1 month, 1 year. Results in results/ (resumable: stored repetitions are skipped).
# Starts when the given pid has exited and no other run is using the 6 GB GPU.
#   usage: chain_stage2.sh [pid to wait for]
PY=/home/syoon/Research/PRAM-weight-biasing/.venv/bin/python
SRC=/home/syoon/Research/PRAM-weight-biasing/src
L=$SRC/resnet18_stuck_fault/logs
cd $SRC || exit 1
if [ -n "$1" ]; then
  echo "[chain2] waiting for pid $1  $(date '+%F %T')"
  tail --pid=$1 -f /dev/null
fi
while pgrep -f "run_inference|run_stage7|run_power" > /dev/null; do sleep 30; done
echo "[chain2] GPU free, start  $(date '+%F %T')"

RUN="$PY -u -m resnet18_stuck_fault.run_inference --n-rep 10 --times 1 86400 2592000 31104000"

block() {   # $1 = name, $2 = models, $3 = mappings
  for C in "0 0 0" "1 1 1"; do
    echo "[chain2] $1  noise [$C]  SA-high  start  $(date '+%F %T')"
    $RUN --models $2 --mapping $3 --noise $C --fault high --levels 0 0.01 0.03 0.1 0.3 1 3 >> $L/stage2.log 2>&1
    echo "[chain2] $1  noise [$C]  SA-high  exit code $?  $(date '+%F %T')"
    echo "[chain2] $1  noise [$C]  SA-low  start  $(date '+%F %T')"
    $RUN --models $2 --mapping $3 --noise $C --fault low --levels 0.1 0.3 1 3 10 20 >> $L/stage2.log 2>&1
    echo "[chain2] $1  noise [$C]  SA-low  exit code $?  $(date '+%F %T')"
  done
}

block "1: S7 methods"       "original drr40"             "naive pDCM66 DCM"
block "2: DRR-20/60%"       "drr20 drr60"                "naive pDCM66 DCM"
block "3: pDCM 33%"         "original drr20 drr40 drr60" "pDCM33"
echo "[chain2] all done  $(date '+%F %T')"
