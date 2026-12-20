#!/bin/bash
# reset.sh SEEDS ; former reset arms on inv001gfb, this machine's seeds
SEEDS=$1
K=$HOME/tmp/kss/ln; CODE=$K/code_gray; B=$K/gray/reset; SWEEP=$K/yoked/knorm2sigma3inv001gfbgray; PY=$HOME/venv3/bin/python
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim
eval "$(sed -n '/^OPTS=(/,/goal_uniform_fallback/p' $K/yoked/yk_knorm2sigma3inv001gfbgray.sh)"
[ ${#OPTS[@]} -gt 20 ] && [[ "${OPTS[*]}" == *visual_gray=True* ]] || { echo "gray options not read"; exit 1; }
L(){ echo "$(date '+%F %T') $*" >> $B/pilot.log; }
cd $CODE/src
for arm in pol comp polcomp sens; do
  $PY gain_offline.py --root $B/$arm --seeds $SEEDS --every 50 --early 500 --stages former --parallel 4 --skip-done >> $B/$arm/early.out 2>&1
  L "early $arm exit $?"
done
L "ALL DONE $SEEDS"
