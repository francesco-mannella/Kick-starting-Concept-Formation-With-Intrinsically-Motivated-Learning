#!/bin/bash
# Fig 8 (each goal imposed on 90 object copies; agent, parasite, former parasite) and Fig S2 (goal map of the demo seed); missing runs are simulated, NPROC at a time here and on the GOAL_HOSTS; REPLAY_ONLY: only the simulations, here (of JOBS, lines "group seed epoch chunk", if given)
source "$(dirname "$0")/config.sh"
set -e
[ -n "$REPLAY_ONLY" ] || need_demo
G=$AN/goals; EPOCHS="50 100 250 500 1499"
mkdir -p $G/out $G/log $G/ckpt/former $OUT/goals
# several calls can run at the same time, so an existing link is left alone
link(){ [ -L $2 ] || ln -sn $1 $2 2>/dev/null || [ -L $2 ]; }
# checkpoints as goals2.py reads them: parasite/ is the sweep, former/parasite_<seed> the runs of former_<seed>
link $SWEEP $G/ckpt/parasite
for s in $(seed_list); do mkdir -p $G/ckpt/former/parasite_$s/simulations; link $SWEEP/former_$s/simulations/former_$s $G/ckpt/former/parasite_$s/simulations/parasite_$s; done
export S=$G CKPT=$G/ckpt
cd $PIPE/lib
missing(){ for c in 0 1 2 3; do for e in $EPOCHS; do for s in $(seed_list); do for g in agent parasite former; do
  [ -f $G/out/$(printf %s_%d_%06d_%d.npz $g $s $e $c) ] || echo "$g $s $e $c"; done; done; done; done; }
jobs=${JOBS:-$(missing)}
if [ -n "$jobs" ] && [ -n "$GOAL_HOSTS" ] && [ -z "$REPLAY_ONLY" ]; then
  # what the other machines could not do is simulated below
  echo "$jobs" | $PY goals_split.py "$MAIN_HOST:${NPROC:-12} $GOAL_HOSTS" || echo "goals_split.py exit $?, the rest runs here"
  jobs=$(missing)
fi
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-40G} xargs -P ${NPROC:-12} -L1 sh -c "$PY -W ignore goals2.py \$0 \$1 \$2 \$3 4 > $G/log/\$0_\$1_\$2_\$3.out 2>&1"
fi
[ -z "$REPLAY_ONLY" ] || exit 0
# a table newer than every replay of its epoch is kept: table <epoch> <top> <pct>
table(){ local f=$G/res/$(printf %06d_%s_%s.csv $1 $2 $3)
  [ -f $f ] && [ -z "$(find $G/out/ -name "*_$(printf %06d $1)_*.npz" -newer $f -print -quit)" ] || TOP=$2 PCT=$3 $PY goals_analyse.py $1 agent,parasite,former ${NPROC:-12}; }
for e in $EPOCHS; do table $e 10 95; done
# Supplement table: other TOP and PCT at epoch 1499
for v in "5 95" "20 95" "10 80" "10 99"; do table 1499 $v; done
$PY goals_per_object.py ${NPROC:-12}
$PY fig_goals.py $OUT/goals
$PY -W ignore goal_map_data.py
$PY fig_goal_map.py
