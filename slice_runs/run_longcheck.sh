#!/bin/bash
# Long stability check of slice_nonhydrostatic_timestep.py with the hydrostatic
# pressure split: both cases at delta = 0.1 and 0.005, 1000 wave periods at 200
# steps per period (200,000 steps each), dense red-black. The four runs go side
# by side with 4 threads each. Run from the repo root:
#   tmux new -d -s nh_longcheck 'bash slice_runs/run_longcheck.sh'
# Logs: slice_runs/logs/longcheck_<case>_delta<delta>.log
PY="conda run --no-capture-output -n sslabluenv python test/validation/slice_nonhydrostatic_timestep.py"
PERIODS=${PERIODS:-1000}
for c in surface internal; do
  for d in 0.1 0.005; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SSLABLU_CASE=$c SSLABLU_DELTA=$d \
      SSLABLU_PERIODS=$PERIODS SSLABLU_NSTEPS=$((200 * PERIODS)) SSLABLU_DTCONV=0 \
      $PY > slice_runs/logs/longcheck_${c}_delta${d}.log 2>&1 &
  done
done
wait
echo "all done: $(date)" > slice_runs/logs/longcheck_done.txt
