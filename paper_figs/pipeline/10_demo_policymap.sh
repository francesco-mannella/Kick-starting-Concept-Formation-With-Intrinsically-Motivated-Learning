#!/bin/bash
# Fig 3 (demo episode), Fig 4 (visual and policy maps) and Fig S1 (policy maps of agent and parasite)
source "$(dirname "$0")/config.sh"
need_demo; : "${DEMO_ENV_SEED:?}" "${DEMO_EPISODE:?}" "${DEMO_GOAL:?}"
set -e
n=parasite_$(printf %03d $DEMO_SEED)
ck=$SWEEP/analysis/demos_work/seed_$DEMO_SEED/$n/simulations/$n/storage/final_ckpt
tag=s${DEMO_SEED}_e${DEMO_ENV_SEED}_ep${DEMO_EPISODE}_g${DEMO_GOAL}
[ ! -d $OUT/fig3 ] || [ "$(cat $OUT/fig3/tag 2>/dev/null)" = $tag ] || mv $OUT/fig3 $OUT/fig3_before_$(date +%H%M%S)
mkdir -p $OUT/fig3
echo $tag > $OUT/fig3/tag
mkdir -p $OUT/fig3/render $OUT/fig3/final/{episodes,demos,logs,goal_frames} $OUT/fig4
cd $OUT/fig3/render
cp $ck/main.dump.npy $ck/weights.npy .
capped 6G $PY $CODE/src/run_evaluation.py -n 1 -s $DEMO_ENV_SEED -p > render.log 2>&1
cp trajectory_df.csv weights.npy main.dump.npy ../final/
cp episodes/episode_*_0.gif ../final/episodes/
cd ../final
capped 6G $PY $PIPE/lib/fig3_bodies.py $DEMO_ENV_SEED $DEMO_EPISODE > bodies.log 2>&1
capped 6G $PY $PIPE/lib/fig3.py $DEMO_ENV_SEED $DEMO_EPISODE $DEMO_GOAL $DEMO_STEPS > fig3.log 2>&1
cd $OUT/fig4
for who in agent parasite; do capped 6G $PY $PIPE/lib/roll.py $DEMO_SEED $who; done
capped 6G $PY $PIPE/lib/fig4_maps.py $DEMO_SEED
