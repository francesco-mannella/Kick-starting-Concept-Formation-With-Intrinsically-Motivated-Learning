#!/bin/bash
# Figs S3 (goal sequences) and S4 (example episode)
source "$(dirname "$0")/config.sh"
set -e
need_demo
mkdir -p $OUT/seq && cd $OUT/seq
seed_list | capped 16G xargs -P ${NPROC:-4} -I{} sh -c "$PY $PIPE/lib/seqrun.py {} > run_{}.out 2>&1"
$PY $PIPE/lib/seqan.py > seqan.out
$PY $PIPE/lib/seqan2.py
capped 6G $PY $PIPE/lib/demo_gray.py
$PY $PIPE/lib/fig_seq.py
