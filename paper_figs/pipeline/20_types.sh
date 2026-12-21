#!/bin/bash
# Fig 5 (movement types)
source "$(dirname "$0")/config.sh"
set -e
need_demo
mkdir -p $OUT/fig5 && cd $OUT/fig5
capped 8G $PY $PIPE/lib/fig5_data.py $SWEEP/analysis fig5.npz $DEMO_SEED
$PY $PIPE/lib/replot_types.py fig5.npz .
