#!/bin/bash
# reset.sh SEEDS ; former reset arms on inv001gfb, this machine's seeds
SEEDS=$1; B=$2
source "$(dirname "$0")/../config.sh"
SWEEP_DB_ROOT=$SWEEP
mkdir -p $B
eval "$(sed -n '/^OPTS=(/,/goal_uniform_fallback/p' $PIPE/00_sweep.sh)"
[ ${#OPTS[@]} -gt 20 ] && [[ "${OPTS[*]}" == *visual_gray=True* ]] || { echo "gray options not read"; exit 1; }
L(){ echo "$(date '+%F %T') $*" >> $B/pilot.log; }
$PY $PIPE/lib/former_reset.py --sweep $SWEEP --out $B --seeds $SEEDS --epoch $LAST > $B/reset_weights.out 2>&1 || { L "weights FAILED"; exit 1; }
cd $CODE/src
train(){ # train ARM SEEDS EPOCHS
  R=$B/$1
  [ -f $R/runs.db ] || $PY -c "import sqlite3,sys; sqlite3.connect(sys.argv[1]).execute('PRAGMA journal_mode=WAL')" $R/runs.db
  $PY launch_fig567.py --root $R --seeds $2 --epochs $3 --pretrain-epoch $LAST --stages former --max-parallel ${NPROC_RESET:-5} "${OPTS[@]}" >> $R/launch.out 2>&1
}
S0=${SEEDS%-*}
train ctrl $S0 20
$PY - $B/ctrl/runs.db $SWEEP/runs.db former_$S0 <<'PYEOF' >> $B/pilot.log 2>&1
import sqlite3, sys
def read(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    return {(s, k): v for s, k, v in c.execute("select m.step, m.key, m.value from metrics m join runs r on r.id=m.run_id where r.name=?", (sys.argv[3],))}
a, b = read(sys.argv[1]), read(sys.argv[2])
common = [k for k in a if k in b]
diff = [k for k in common if a[k] != b[k] and not (a[k] is None or b[k] is None) and abs(a[k] - b[k]) > 1e-9]
print(f"code check {sys.argv[3]} 20 epochs: {len(common)} values compared, {len(diff)} differ", sorted(diff)[:5])
sys.exit(0 if common and not diff else 1)
PYEOF
[ $? = 0 ] || { L "code check FAILED"; exit 1; }
grep -q '"visual_gray": true' $B/ctrl/former_$S0/sim.log && grep -q '"internal_size": 400' $B/ctrl/former_$S0/sim.log && grep -q '"internal_sigma": 6.0' $B/ctrl/former_$S0/sim.log && grep -q '"match_sigma": 3.0' $B/ctrl/former_$S0/sim.log || { L "ctrl run NOT gray or NOT 20x20"; exit 1; }
for pair in "pol comp" "polcomp sens"; do
  for arm in $pair; do train $arm $SEEDS $RESET_EPOCHS & done
  wait; L "train done $pair"
done
for arm in pol comp polcomp sens; do
  $PY gain_offline.py --root $B/$arm --seeds $SEEDS --every 50 --early 500 --stages former --parallel ${NPROC_GAIN:-7} --skip-done > $B/$arm/early.out 2>&1
  L "early $arm exit $?"
done
L "ALL DONE $SEEDS"
