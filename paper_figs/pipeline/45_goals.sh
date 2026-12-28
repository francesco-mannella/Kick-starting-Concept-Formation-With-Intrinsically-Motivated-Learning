#!/bin/bash
# Fig 8 (each goal imposed on 90 object copies; agent, parasite, former parasite) and Fig S1 (goal map of the demo seed); missing runs are simulated, NPROC at a time; REPLAY_ONLY: only the simulations, of the SEEDS and GOAL_GROUPS given
source "$(dirname "$0")/config.sh"
set -e
G=$AN/goals; EPOCHS=$(upto 50 100 250 500)
mkdir -p $G/out $G/log $G/lock $G/ckpt/former $OUT/goals
# checkpoints as goals2.py reads them: parasite/ is the sweep, former/parasite_<seed> the runs of former_<seed>
ln -sfn $SWEEP $G/ckpt/parasite
for s in $(seed_list); do mkdir -p $G/ckpt/former/parasite_$s/simulations; ln -sfn $SWEEP/former_$s/simulations/former_$s $G/ckpt/former/parasite_$s/simulations/parasite_$s; done
export S=$G CKPT=$G/ckpt
cd $PIPE/lib
# lock/: a second call of this script at the same time takes other jobs
jobs=$(for c in 0 1 2 3; do for e in $EPOCHS; do for s in $(seed_list); do for g in ${GOAL_GROUPS:-agent parasite former}; do
  [ -f $G/out/$(printf %s_%d_%06d_%d.npz $g $s $e $c) ] || echo "$g $s $e $c"; done; done; done; done)
if [ -n "$jobs" ]; then
  echo "$jobs" | capped ${MEM:-40G} xargs -P ${NPROC:-12} -L1 sh -c "o=\$(printf %s_%d_%06d_%d \$0 \$1 \$2 \$3); [ -f $G/out/\$o.npz ] && exit 0; mkdir $G/lock/\$o 2>/dev/null || exit 0; $PY -W ignore goals2.py \$0 \$1 \$2 \$3 4 > $G/log/\$0_\$1_\$2_\$3.out 2>&1; r=\$?; rmdir $G/lock/\$o; exit \$r"
fi
[ -z "$REPLAY_ONLY" ] || exit 0
need_demo
T0=$($PY -c "from config import map_side; print(map_side() ** 2 // 10)")
for e in $EPOCHS; do [ -f $G/res/$(printf %06d $e)_${T0}_95.csv ] || $PY goals_analyse.py $e agent,parasite,former ${NPROC:-12}; done
# Supplement table: other TOP and PCT at the last epoch
T=$($PY -c "from config import map_side; print(map_side() ** 2 // 10)")
for v in "$((T / 2)) 95" "$((2 * T)) 95" "$T 80" "$T 99"; do [ -f $G/res/$(printf %06d $LAST)_${v% *}_${v#* }.csv ] || TOP=${v% *} PCT=${v#* } $PY goals_analyse.py $LAST agent,parasite,former ${NPROC:-12}; done
$PY fig_goals.py $OUT/goals
$PY -W ignore goal_map_data.py
$PY fig_goal_map.py
