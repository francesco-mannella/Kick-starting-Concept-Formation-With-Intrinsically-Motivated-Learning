#!/bin/bash
# Fig 7 (control over effects): I(C;E) and I(G;E) of the agent and the parasite; missing replays are simulated, NPROC at a time; REPLAY_ONLY: only the emp2 replays (as on the EMP_EXTRA_HOSTS)
source "$(dirname "$0")/config.sh"
set -e
SH=$AN/emp/mind2/out2; FA=$AN/emp/free_agent; FP=$AN/emp/free_par
EPOCHS=$(upto 50 100 250 500 1000); EARLY="10 20 30 40"
mkdir -p $SH $FA $FP $OUT/emp
jobs=$(for e in $EPOCHS; do for s in $(seed_list); do for c in 0 1 2 3; do
  [ -f $SH/$(printf emp2_%d_%06d_%d.npz $s $e $c) ] || echo "$s $e $c"; done; done; done)
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-20G} xargs -P ${NPROC:-10} -L1 sh -c "$PY $PIPE/lib/emp2.py $SWEEP \$0 \$1 \$2 4 150 $SH > $OUT/emp/log_\$0_\$1_\$2.out 2>&1"
fi
[ -z "$REPLAY_ONLY" ] || exit 0
for e in $EARLY; do for s in $(seed_list); do [ -f $EARLY_RUNS/parasite_$s/simulations/parasite_$s/storage/$(printf %06d $e)/weights-parasite.npy ] || { echo "no epoch $e checkpoint of seed $s in $EARLY_RUNS"; exit 1; }; done; done
# free runs of the agent before epoch 50 and of the parasite at every epoch; epochs 10-40 come from EARLY_RUNS
jobs=$(for e in $EARLY; do for s in $(seed_list); do [ -f $FA/$(printf free_%d_%06d.npz $s $e) ] || echo "free_agent $EARLY_RUNS $s $e $FA"; done; done
  for e in $EARLY $EPOCHS; do r=$SWEEP; [ $e -ge 50 ] || r=$EARLY_RUNS; for s in $(seed_list); do [ -f $FP/$(printf free_%d_%06d.npz $s $e) ] || echo "free_par $r $s $e $FP"; done; done)
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-20G} xargs -P ${NPROC:-10} -L1 sh -c "$PY $PIPE/lib/\$0.py \$1 \$2 \$3 \$4 > $OUT/emp/log_\$0_\$2_\$3.out 2>&1"
fi
cd $OUT/emp
for e in $EPOCHS; do $PY $PIPE/lib/emp_merge2.py $SH $e; done
$PY -c "import pandas as pd; d=pd.read_csv('emp3_$LAST.csv'); d[d['mode']=='relearned'].drop(columns=['epoch','mode']).to_csv('emp2_${LAST}_all.csv', index=False)"
EARLY_RUNS=$EARLY_RUNS $PY $PIPE/lib/ige.py
$PY $PIPE/lib/fig7.py
