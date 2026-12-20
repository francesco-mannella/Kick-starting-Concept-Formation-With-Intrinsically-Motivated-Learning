#!/bin/bash
# early_train.sh SEEDS ; agent runs of the first 100 epochs on knorm2sigma3inv001gfb, checkpoints every 10 epochs
SEEDS=$1
K=$HOME/tmp/kss/ln; CODE=$K/code_yoked; B=$K/early; PY=$HOME/venv3/bin/python
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim
eval "$(sed -n '/^OPTS=(/,/goal_uniform_fallback/p' $K/pilot_former_gfb/yk_gfb_opts.sh)"
[ ${#OPTS[@]} -gt 20 ] || { echo "options not read"; exit 1; }
mkdir -p $B; cd $CODE/src
[ -f $B/runs.db ] || $PY -c "import sqlite3,sys; sqlite3.connect(sys.argv[1]).execute('PRAGMA journal_mode=WAL')" $B/runs.db
echo "$(date '+%F %T') train start $SEEDS" >> $B/early.log
$PY launch_fig567.py --root $B --seeds $SEEDS --epochs 101 --epochs-to-test 10 --stages parasite --max-parallel 5 "${OPTS[@]}" >> $B/launch.out 2>&1
echo "$(date '+%F %T') train exit $?" >> $B/early.log
