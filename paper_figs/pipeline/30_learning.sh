#!/bin/bash
# Fig 6 (learning curves) and Fig S2 (former parasite restart), which share the alignment table
source "$(dirname "$0")/config.sh"
set -e
need=0
for s in $(seed_list); do [ $(ls $SWEEP/analysis/events_lost/*_${s}_*.json 2>/dev/null | wc -l) -eq $N_EVENT ] || need=1; done
if [ $need = 1 ]; then capped ${MEM:-20G} $PY $PIPE/lib/events_run.py; fi
[ -z "$REPLAY_ONLY" ] || exit 0
mkdir -p $OUT/bump && cd $OUT/bump
capped 8G $PY $PIPE/lib/bump.py > bump.out
capped 8G $PY $PIPE/lib/cross.py > cross.out
capped 8G $PY $PIPE/lib/rho.py > rho.out
$PY $PIPE/lib/fig_bump.py
$PY $PIPE/lib/fig6.py
