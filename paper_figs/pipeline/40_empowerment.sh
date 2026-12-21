#!/bin/bash
# Fig 7 (empowerment); missing chunks are simulated, NPROC at a time
source "$(dirname "$0")/config.sh"
set -e
SH=$AN/emp/mind2/out2
EPOCHS="50 100 250 500 1000 1499"
mkdir -p $SH $OUT/emp
jobs=$(for e in $EPOCHS; do for s in $(seed_list); do for c in 0 1 2 3; do
  [ -f $SH/$(printf emp2_%d_%06d_%d.npz $s $e $c) ] || echo "$s $e $c"; done; done; done)
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-20G} xargs -P ${NPROC:-10} -L1 sh -c "$PY $PIPE/lib/emp2.py $SWEEP \$0 \$1 \$2 4 150 $SH > $OUT/emp/log_\$0_\$1_\$2.out 2>&1"
fi
[ -z "$REPLAY_ONLY" ] || exit 0
cd $OUT/emp
for e in $EPOCHS; do $PY $PIPE/lib/emp_merge2.py $SH $e; done
$PY -c 'import pandas as pd; d=pd.read_csv("emp3_1499.csv"); d[d["mode"]=="relearned"].drop(columns=["epoch","mode"]).to_csv("emp2_1499_all.csv", index=False)'
$PY $PIPE/lib/fig7_hgc.py
