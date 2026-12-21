#!/bin/bash
# Fig 10 (reset arms); needs 60_early.sh. TRAIN=<first>-<last> first trains the arms for those seeds (hours)
source "$(dirname "$0")/config.sh"
set -e
if [ -n "$TRAIN" ]; then bash $PIPE/lib/reset_train.sh $TRAIN ${RESET_DIR:-$AN/reset/s$TRAIN}; fi
roots=$(ls -d $AN/reset/*/pol/runs.db | sed 's#/pol/runs.db##' | paste -sd,)
[ -n "$roots" ] || { echo "no reset runs in $AN/reset: run with TRAIN=$SEEDS"; exit 1; }
mkdir -p $OUT/tables $OUT/fig10
$PY $PIPE/lib/reset_tables.py $SWEEP/runs.db $roots $OUT/tables
$PY $PIPE/lib/replot_reset.py $OUT/tables $OUT/fig10/fig_reset.png
