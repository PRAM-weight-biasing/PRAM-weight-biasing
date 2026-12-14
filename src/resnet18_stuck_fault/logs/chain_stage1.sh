#!/bin/bash
# Stage 1 (PLAN.md): f = 0 check on the GPU, then the pilot. Starts when the given pid (the chain that is using
# the GPU) has exited and no run_inference process is left: the 6 GB GPU cannot hold two runs.
#   usage: chain_stage1.sh <pid to wait for>
PY=/home/syoon/Research/PRAM-weight-biasing/.venv/bin/python
SRC=/home/syoon/Research/PRAM-weight-biasing/src
L=$SRC/resnet18_stuck_fault/logs
cd $SRC || exit 1
if [ -n "$1" ]; then
  echo "[chain1] waiting for pid $1  $(date '+%F %T')"
  tail --pid=$1 -f /dev/null
fi
while pgrep -f "run_inference|run_stage7|run_power" > /dev/null; do sleep 30; done
echo "[chain1] GPU free, start  $(date '+%F %T')"

RUN="$PY -u -m resnet18_stuck_fault.run_inference --models original --mapping naive DCM --n-rep 3 --results-dir $SRC/resnet18_stuck_fault/results/stage1"

# (a) f = 0 against resnet18_prog_noise (same seeds)
for C in "0 0 1" "1 1 1"; do
  echo "[chain1] f = 0, noise [$C]  start  $(date '+%F %T')"
  $RUN --noise $C --fault high --levels 0 >> $L/stage1.log 2>&1
  echo "[chain1] f = 0, noise [$C]  exit code $?  $(date '+%F %T')"
done
$PY -m resnet18_stuck_fault.check_f0 > $L/check_f0.log 2>&1
RC=$?
cat $L/check_f0.log
if [ $RC -ne 0 ]; then
  echo "[chain1] f = 0 check failed -> pilot not started  $(date '+%F %T')"
  exit 1
fi

# (b) pilot: Original, naive and DCM, [0, 0, 0], 3 reps, all levels of PLAN.md 3.2
echo "[chain1] pilot SA-high  start  $(date '+%F %T')"
$RUN --noise 0 0 0 --fault high --levels 0 0.01 0.03 0.1 0.3 1 3 >> $L/stage1.log 2>&1
echo "[chain1] pilot SA-high  exit code $?  $(date '+%F %T')"
echo "[chain1] pilot SA-low  start  $(date '+%F %T')"
$RUN --noise 0 0 0 --fault low --levels 0.1 0.3 1 3 10 20 >> $L/stage1.log 2>&1
echo "[chain1] pilot SA-low  exit code $?  $(date '+%F %T')"
echo "[chain1] all done  $(date '+%F %T')"
