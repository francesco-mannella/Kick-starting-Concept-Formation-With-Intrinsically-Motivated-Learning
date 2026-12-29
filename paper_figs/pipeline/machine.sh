#!/bin/bash
# all training and replays of this machine's seeds: machine.sh mind1|mind2|live (seeds in config.sh); log runs/queue.log
source "$(dirname "$0")/config.sh"
export PART=${1:?machine name}
v=SEEDS_$PART; export SEEDS=${SEEDS_OVERRIDE:-${!v}}
: "${SEEDS:?no seeds for $PART in config.sh}"
export PY MIN_FREE_G MIN_DISK_G PYTHONPATH=$PYTHONPATH OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
if [ $PART = davide ]; then export ONLY=${ONLY_FIRST:-$AWAY} ASSUME=1; elif [ -z "$SEEDS_OVERRIDE" ]; then export SKIP=$AWAY; fi
mkdir -p $STUDY/runs
echo "$(date '+%F %T') $PART seeds $SEEDS code $(git -C $CODE describe --always --dirty)" >> $STUDY/runs/queue.log
exec $PY -u $PIPE/lib/local_queue.py >> $STUDY/runs/queue.out 2>&1
