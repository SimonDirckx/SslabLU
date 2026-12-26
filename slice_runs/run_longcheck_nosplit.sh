#!/bin/bash
# Control for run_longcheck.sh: the same thin-domain runs WITHOUT the hydrostatic
# pressure split (SSLABLU_SPLIT=0), 300 periods, to tell whether the slow growth
# of the leaf-edge divergence comes from the split. Run from the repo root:
#   tmux new -d -s nh_longcheck_nosplit 'bash slice_runs/run_longcheck_nosplit.sh'
PY="conda run --no-capture-output -n sslabluenv python test/validation/slice_nonhydrostatic_timestep.py"
PERIODS=${PERIODS:-300}
for c in surface internal; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SSLABLU_CASE=$c SSLABLU_DELTA=0.005 SSLABLU_SPLIT=0 \
    SSLABLU_PERIODS=$PERIODS SSLABLU_NSTEPS=$((200 * PERIODS)) SSLABLU_DTCONV=0 \
    $PY > slice_runs/logs/longcheck_nosplit_${c}_delta0.005.log 2>&1 &
done
wait
echo "all done: $(date)" > slice_runs/logs/longcheck_nosplit_done.txt
