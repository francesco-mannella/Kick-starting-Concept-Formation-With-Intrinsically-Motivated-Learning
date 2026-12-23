#!/bin/bash
# Fig S5 (type entropy)
source "$(dirname "$0")/config.sh"
set -e
mkdir -p $OUT/tables
capped ${MEM:-20G} $PY $PIPE/lib/ent_record.py gray ${NPROC_ENT:-4}
[ -z "$REPLAY_ONLY" ] || exit 0
capped 20G $PY $PIPE/lib/ent_stats.py gray ${NPROC:-10}
$PY $PIPE/lib/fig8.py
