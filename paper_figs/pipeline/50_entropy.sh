#!/bin/bash
# Fig 8 (type entropy)
source "$(dirname "$0")/config.sh"
set -e
mkdir -p $OUT/tables
capped 20G $PY $PIPE/lib/ent_record.py gray ${NPROC:-10}
capped 20G $PY $PIPE/lib/ent_stats.py gray ${NPROC:-10}
$PY $PIPE/lib/fig8.py
