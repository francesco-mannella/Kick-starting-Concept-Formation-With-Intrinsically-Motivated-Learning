#!/bin/bash
# Fig 7 (control over the object): I(C;E) and I(G;E) of the agent and the parasite from their free runs, read during the first goal; missing runs are simulated, NPROC at a time
# E: region of the trained active agent's touch map at the first contact (touch_effect.py, Fig 7); kind of contact (ige.py, supplement)
source "$(dirname "$0")/config.sh"
set -e
FA=$AN/emp/first_goal_agent; FP=$AN/emp/first_goal_par
EPOCHS="50 100 250 500 1000 1499"; EARLY="10 20 30 40"
mkdir -p $FA $FP $OUT/emp
for e in $EARLY; do for s in $(seed_list); do [ -f $EARLY_RUNS/parasite_$s/simulations/parasite_$s/storage/$(printf %06d $e)/weights-parasite.npy ] || { echo "no epoch $e checkpoint of seed $s in $EARLY_RUNS"; exit 1; }; done; done
both(){ [ -f $1/$(printf free_%d_%06d.npz $2 $3) ] && [ -f $1/$(printf touch_%d_%06d.npz $2 $3) ]; }
# epochs 10-40 come from EARLY_RUNS
jobs=$(for e in $EARLY $EPOCHS; do r=$SWEEP; [ $e -ge 50 ] || r=$EARLY_RUNS; for s in $(seed_list); do
  both $FA $s $e || echo "free_agent $r $s $e $FA"; both $FP $s $e || echo "free_par $r $s $e $FP"; done; done)
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-20G} xargs -P ${NPROC:-10} -L1 sh -c "$PY $PIPE/lib/\$0.py \$1 \$2 \$3 \$4 > $OUT/emp/log_\$0_\$2_\$3.out 2>&1"
fi
cd $OUT/emp
EARLY_RUNS=$EARLY_RUNS $PY $PIPE/lib/ige.py
EARLY_RUNS=$EARLY_RUNS $PY $PIPE/lib/touch_effect.py
$PY $PIPE/lib/fig7.py
