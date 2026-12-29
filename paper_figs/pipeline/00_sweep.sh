#!/bin/bash
# Full sweep, run from a copy of the repo on each machine: PEER with "00_sweep.sh m1", then MAIN with "00_sweep.sh m2".
# m1 trains SEEDS_PEER; m2 trains SEEDS_MAIN, pulls and merges the peer runs, runs the sweep analyses, figures and report.
ROLE=${1:?m1 or m2}
source "$(dirname "$0")/config.sh"
EPOCHS=${EPOCHS:-1500}; LAST=$((EPOCHS-1))
ALL=${SEEDS_MAIN%-*}-${SEEDS_PEER#*-}
range(){ seq ${1%-*} ${1#*-}; }
ROOT=$SWEEP; P=$STUDY/runs/pipeline.log; PEER_ROOT=$PEER_STUDY/runs/sweep; PEER_LOG=$PEER_STUDY/runs/pipeline.log
NAME="triangle, disc and square at three positions; gray visual input with arm and gripper, competence update averaged over repeated goals, corrected competence kernel, one-frame visual update"
DESC="Objects: a triangle (6 x 9, base angle 112.5 degrees), a disc (12 corners, 8 x 8) and a square (5 x 5), each fixed at its own position, instead of three squares at one position. Otherwise as knorm2sigma3inv001gfb, the paper's sweep, except for the visual input: 24x24 grayscale fovea (luminance 0.299 R, 0.587 G, 0.114 B of the colour image, white background, all visible bodies, arm about 0.7, object about 0.11) instead of the binary object-only retina (visual_gray=True, visual_binary=False), the competence update, which averages the values of a goal repeated in the batch instead of keeping the last one (predictor_dup_mean=True), and the kernel of the global competence, whose weights now sum to 1 for each node (before, nodes near the border of the grid counted too much), with the competence gain raised from 5 to 6 (decay=6.0) to keep the previous level of competence, and the visual map update, which now learns only at match events, from the one frame that selected the goal (among the frames whose winner was the goal, the closest to its prototype), modulated by the match like the other maps, instead of from all 25 frames before each goal selection. Weights also saved every 10 epochs without evaluation (snapshot_every=10), for Fig 7. Seeds $SEEDS_MAIN trained on $MAIN_HOST, $SEEDS_PEER on $PEER_HOST. Analyses by the rebuilt scripts: switch small/large deviation thresholds 10/30 deg; no toward/away, node-moved or proprio-out-of-range values; no p values against MIN."
OPTS=(-o 'local_comp_norm=True' -o 'local_decay=2.0' -o 'internal_sigma=3.0' -o 'policy_prune=0.0' -o 'map_update="ema"' -o 'map_ema_eta=1.0' -o 'policy_update="ema"' -o 'policy_ema_eta=1.0'
  -o 'obj_set="shapes3big"' -o 'obj_pos_kind={"triangle":[14.69,10.76],"disc":[15.63,13.41],"square":[16.62,8.94]}' -o 'obj_rot_kind={"triangle":112.5}'
  -o 'obj_stretch_conditions=[1]' -o 'obj_rotation_conditions=[0.0,0.392699,0.785398]' -o 'policy_base_arm=[0.8,-1.3,-1.3]'
  -o 'policy_base=1.3' -o 'visual_pixels=24' -o 'visual_binary=False' -o 'visual_gray=True' -o 'visual_size=576' -o 'fovea_range=8.0' -o 'match_incr_inv=0.01' -o 'goal_uniform_fallback=True' -o 'predictor_dup_mean=True' -o 'decay=6.0' -o 'snapshot_every=10')
cd $CODE/src; mkdir -p $ROOT
[ -f $ROOT/runs.db ] || $PY -c "import sqlite3,sys; sqlite3.connect(sys.argv[1]).execute('PRAGMA journal_mode=WAL')" $ROOT/runs.db
M(){ echo "$(date '+%F %T') $*" >> $P; }
stage(){ # stage SEEDS STAGE
  $PY launch_fig567.py --root $ROOT --seeds $1 --epochs $EPOCHS --pretrain-epoch $LAST --stages $2 --max-parallel 10 "${OPTS[@]}" >> $ROOT/launch_$2_$1.out 2>&1
  for s in $(seq ${1%-*} ${1#*-}); do n=$(printf parasite_%03d $s); [ $2 != parasite ] || grep -q '"visual_gray": true' $ROOT/$n/sim.log || { M "$ROLE $n is NOT gray, stop"; exit 1; }
    [ $2 != parasite ] || grep -q '"predictor_dup_mean": true' $ROOT/$n/sim.log || { M "$ROLE $n has no predictor_dup_mean, stop"; exit 1; }; done
  if grep -qE " (failed|blocked) " $ROOT/progress.txt; then M "$ROLE $2 FAILED: $(grep -E ' (failed|blocked) ' $ROOT/progress.txt | tr '\n' ';')"; exit 1; fi
}
gain(){ # gain SEEDS
  $PY gain_offline.py --root $ROOT --seeds $1 --every 250 --parallel ${NPROC_GAIN:-8} > $ROOT/gain_$1.out 2>&1; M "$ROLE gain exit $?"
  $PY gain_offline.py --root $ROOT --seeds $1 --every 50 --early 500 --parallel ${NPROC_GAIN:-8} --skip-done > $ROOT/early_$1.out 2>&1; M "$ROLE early exit $?"
}
wait_m1(){ until ssh $SSHO $PEER_HOST "grep -q '$1' $PEER_LOG" 2>/dev/null; do
  ssh $SSHO $PEER_HOST "grep -q 'm1 .* FAILED' $PEER_LOG" 2>/dev/null && { M "m2 stop: peer failed"; exit 1; }; sleep 120; done; }

if [ $ROLE = m1 ]; then
  S=$SEEDS_PEER
  M "m1 start"; stage $S parasite; M "m1 ACTIVE DONE"
  stage $S former; M "m1 FORMER DONE"
  gain $S; M "m1 GAIN DONE"
  exit 0
fi

S=$SEEDS_MAIN
M "m2 start"; stage $S parasite; M "m2 ACTIVE DONE"
# the formers train while the active analyses run
stage $S former & FORMER=$!
wait_m1 "m1 ACTIVE DONE"
for s in $(range $SEEDS_PEER); do rsync -a $PEER_HOST:$PEER_ROOT/parasite_$s $ROOT/; done; M "m2 pulled mind1 active runs"
COMMON="--root $ROOT --out $ROOT/analysis --seeds $ALL --epoch $LAST --id $ID --parallel 2"
$PY size_effect.py export --root $ROOT --run 'parasite_{seed:03d}' --seeds $ALL --epoch $LAST --out $ROOT/analysis/size_effect --policy intact --tag $ID >> $ROOT/analysis_size.out 2>&1
$PY size_effect.py analyze --out $ROOT/analysis/size_effect >> $ROOT/analysis_size.out 2>&1
$PY size_effect.py summary --out $ROOT/analysis/size_effect >> $ROOT/analysis_size.out 2>&1; M "m2 size effect exit $?"
$PY policy_demos.py --sweep $ROOT --work $ROOT/analysis/demos_work --out $ROOT/analysis/demos --seeds $ALL --epoch $LAST --parallel 2 > $ROOT/analysis_demos.out 2>&1 || M "m2 NOTE policy_demos exit $? (see analysis_demos.out)"
for s in $(range $ALL); do n=$(printf parasite_%03d $s)
  $PY policy_map_glyphs.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/analysis/policy_maps/seed_$s > /dev/null 2>&1; done
mkdir -p $ROOT/figures
for f in $ROOT/analysis/demos/*.gif; do [ -e "$f" ] && cp "$f" $ROOT/figures/demo_${f##*/}; done
for d in $ROOT/analysis/policy_maps/seed_*; do cp $d/policy_map.png $ROOT/figures/policy_map_${d##*/}.png; done
for s in $(range $ALL); do n=$(printf parasite_%03d $s)
  $PY plot_policy_weights.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/figures/policy_weights_seed_$s.png --title "seed $s, agent, epoch $LAST" > /dev/null 2>&1; done
M "m2 demos, policy maps, weights done"
$PY tip_kinematics.py $COMMON --name "$NAME" --desc "$DESC" > $ROOT/analysis_tips.out 2>&1; M "m2 tips exit $?"
$PY map_flexibility.py $COMMON --name "$NAME" --desc "$DESC" > $ROOT/analysis_flex.out 2>&1; M "m2 flex exit $?"
$PY behaviour_affordance.py record --root $ROOT --seeds $ALL --epoch $LAST --out $ROOT/analysis/aff_records --parallel 4 > $ROOT/analysis_aff.out 2>&1; M "m2 aff record exit $?"
$PY affordance_page.py --root $ROOT/analysis/aff_records --out $ROOT/analysis --seeds $ALL --id $ID --source aff --parallel 2 \
  --name "$NAME" --desc "$DESC" --date $(date +%F) --sigma 3 --maps 'ema 1' >> $ROOT/analysis_aff.out 2>&1; M "m2 aff page exit $?"
$PY affordance_verify.py --dir $ROOT/analysis/aff_records --entry $ROOT/analysis/artifact/aff/entry.json >> $ROOT/analysis_aff.out 2>&1; M "m2 aff verify exit $?"
M "m2 ACTIVE ANALYSES DONE"
wait $FORMER || { M "m2 former FAILED"; exit 1; }; M "m2 FORMER DONE"
$PY plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures --only 5 6 > $ROOT/fig567.out 2>&1
gain $S; M "m2 GAIN DONE"
wait_m1 "m1 GAIN DONE"
ST=$STUDY/runs/m1stage; mkdir -p $ST
ssh $SSHO $PEER_HOST "cd $PEER_ROOT && python3 -c \"import sqlite3;s=sqlite3.connect('runs.db');d=sqlite3.connect('/tmp/${ID}_m1.db');s.backup(d)\""
rsync -a $PEER_HOST:/tmp/${ID}_m1.db $ST/runs.db; rsync -a $PEER_HOST:$PEER_ROOT/runs_media $ST/
for s in $(range $SEEDS_PEER); do rsync -a $PEER_HOST:$PEER_ROOT/former_$s $PEER_HOST:$PEER_ROOT/parasite_$s $ROOT/; done
$PY $PIPE/lib/merge_roots.py $ROOT $ST > $ROOT/merge.out 2>&1; M "m2 merged mind1 db (exit $?)"
$PY plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures > $ROOT/fig567.out 2>&1; M "m2 FIGS 5-8 exit $?"
$PY plot_early_learning.py --db $ROOT/runs.db --out $ROOT/figures > $ROOT/fig9.out 2>&1; M "m2 FIG 9 exit $?"
CMD1="python launch_fig567.py --root $ROOT --seeds <$SEEDS_MAIN on $MAIN_HOST, $SEEDS_PEER on $PEER_HOST> --epochs $EPOCHS --pretrain-epoch $LAST --stages parasite --max-parallel 10 ${OPTS[*]}"
CMD2="${CMD1/--stages parasite/--stages former}"
ROPT=(); for ((i=1; i<${#OPTS[@]}; i+=2)); do ROPT+=(--option "${OPTS[$i]}"); done
$PY sweep_report.py $COMMON --name "$NAME" --desc "$DESC" "${ROPT[@]}" --command "$CMD1" --command "$CMD2" \
  --note "seeds $SEEDS_MAIN trained on $MAIN_HOST, $SEEDS_PEER on $PEER_HOST; peer runs (with their gain values) copied over and its runs.db merged with merge_roots.py before Figs 5-9" \
  --note "code: $(git -C $CODE rev-parse --short HEAD 2>/dev/null || echo unknown)${TRAIN_CODE:+; runs trained with $TRAIN_CODE}" > $ROOT/report.out 2>&1
M "m2 report exit $?"; M "ALL DONE"
