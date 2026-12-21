#!/bin/bash
# yoked-control sweep knorm2sigma3inv001gfb split over two machines: m1 (seeds 105-109: train, gain) | m2 (seeds 100-104: train, gain; all active analyses, merge, figures, report)
ROLE=$1
ID=knorm2sigma3inv001gfb; EPOCHS=1500; LAST=1499; ALL=100-109
K=$HOME/tmp/kss/ln; CODE=$K/code_yoked; ROOT=$K/yoked/$ID; P=$K/yoked/$ID.pipeline.log
PY=$HOME/venv3/bin/python
NAME="knorm2sigma3mfix with event threshold 0.01/match and uniform goal fallback"
DESC="grasp3t, three sizes at 16.14,6.2, rotations 0/22.5/45 deg, 24 px binary fovea; internal_sigma 3, sensory and policy maps updated by EMA with eta 1, policy_prune 0, local competence normalized as tanh(2c)/tanh(2) (local_comp_norm=True, local_decay 2). As knorm2sigma3mfix (match-baseline fix) but a match event needs a rise over the onset match of at least 0.01/m, m the match at the event (match_incr_inv=0.01; no event below m=0.1), instead of 0.001; goal_uniform_fallback: when no visual candidate has predicted competence the goal is their uniform average instead of node (0,0) (affects every run from epoch 0; without it seed 109 of knorm2sigma3inv001 locked onto goal (0,0)); success and switch counts are not comparable with earlier sweeps. Code grasp3t 430acba. Seeds 100-104 trained on mind2, 105-109 on mind1. Analyses by the rebuilt scripts: switch small/large deviation thresholds 10/30 deg; no toward/away, node-moved or proprio-out-of-range values; no p values against MIN."
OPTS=(-o 'local_comp_norm=True' -o 'local_decay=2.0' -o 'internal_sigma=3.0' -o 'policy_prune=0.0' -o 'map_update="ema"' -o 'map_ema_eta=1.0' -o 'policy_update="ema"' -o 'policy_ema_eta=1.0'
  -o 'obj_set="grasp3t"' -o 'obj_pos_kind={"still":[16.14,6.2],"movable":[16.14,6.2],"controllable":[16.14,6.2]}'
  -o 'obj_stretch_conditions=[1]' -o 'obj_rotation_conditions=[0.0,0.392699,0.785398]' -o 'policy_base_arm=[0.8,-1.3,-1.3]'
  -o 'policy_base=1.3' -o 'visual_pixels=24' -o 'visual_binary=True' -o 'visual_size=576' -o 'fovea_range=8.0' -o 'match_incr_inv=0.01' -o 'goal_uniform_fallback=True')
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim
cd $CODE/src; mkdir -p $ROOT
[ -f $ROOT/runs.db ] || $PY -c "import sqlite3,sys; sqlite3.connect(sys.argv[1]).execute('PRAGMA journal_mode=WAL')" $ROOT/runs.db
M(){ echo "$(date '+%F %T') $*" >> $P; }
stage(){ # stage SEEDS STAGE
  $PY launch_fig567.py --root $ROOT --seeds $1 --epochs $EPOCHS --pretrain-epoch $LAST --stages $2 --max-parallel 5 "${OPTS[@]}" >> $ROOT/launch_$2_$1.out 2>&1
  if grep -qE " (failed|blocked) " $ROOT/progress.txt; then M "$ROLE $2 FAILED: $(grep -E ' (failed|blocked) ' $ROOT/progress.txt | tr '\n' ';')"; exit 1; fi
}
gain(){ # gain SEEDS
  $PY gain_offline.py --root $ROOT --seeds $1 --every 250 --parallel 4 > $ROOT/gain_$1.out 2>&1; M "$ROLE gain exit $?"
  $PY gain_offline.py --root $ROOT --seeds $1 --every 50 --early 500 --parallel 4 > $ROOT/early_$1.out 2>&1; M "$ROLE early exit $?"
}
wait_m1(){ until ssh -o BatchMode=yes mind1 "grep -q '$1' $P" 2>/dev/null; do
  ssh -o BatchMode=yes mind1 "grep -q 'm1 .* FAILED' $P" 2>/dev/null && { M "m2 stop: mind1 failed"; exit 1; }; sleep 120; done; }

if [ $ROLE = m1 ]; then
  S=105-109
  M "m1 start"; stage $S parasite; M "m1 ACTIVE DONE"
  stage $S former; M "m1 FORMER DONE"
  gain $S; M "m1 GAIN DONE"
  exit 0
fi

S=100-104
M "m2 start"; stage $S parasite; M "m2 ACTIVE DONE"
wait_m1 "m1 ACTIVE DONE"
for s in 105 106 107 108 109; do rsync -a mind1:$ROOT/parasite_$s $ROOT/; done; M "m2 pulled mind1 active runs"
COMMON="--root $ROOT --out $ROOT/analysis --seeds $ALL --epoch $LAST --id $ID --parallel 2"
$PY size_effect.py export --root $ROOT --run 'parasite_{seed:03d}' --seeds $ALL --epoch $LAST --out $ROOT/analysis/size_effect --policy intact --tag $ID >> $ROOT/analysis_size.out 2>&1
$PY size_effect.py analyze --out $ROOT/analysis/size_effect >> $ROOT/analysis_size.out 2>&1
$PY size_effect.py summary --out $ROOT/analysis/size_effect >> $ROOT/analysis_size.out 2>&1; M "m2 size effect exit $?"
$PY policy_demos.py --sweep $ROOT --work $ROOT/analysis/demos_work --out $ROOT/analysis/demos --seeds $ALL --epoch $LAST --parallel 2 > $ROOT/analysis_demos.out 2>&1 || M "m2 NOTE policy_demos exit $? (see analysis_demos.out)"
for s in $(seq 100 109); do n=$(printf parasite_%03d $s)
  $PY policy_map_glyphs.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/analysis/policy_maps/seed_$s > /dev/null 2>&1; done
mkdir -p $ROOT/figures
for f in $ROOT/analysis/demos/*.gif; do [ -e "$f" ] && cp "$f" $ROOT/figures/demo_${f##*/}; done
for d in $ROOT/analysis/policy_maps/seed_*; do cp $d/policy_map.png $ROOT/figures/policy_map_${d##*/}.png; done
for s in $(seq 100 109); do n=$(printf parasite_%03d $s)
  $PY plot_policy_weights.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/figures/policy_weights_seed_$s.png --title "seed $s, agent, epoch $LAST" > /dev/null 2>&1; done
M "m2 demos, policy maps, weights done"
$PY tip_kinematics.py $COMMON --name "$NAME" --desc "$DESC" > $ROOT/analysis_tips.out 2>&1; M "m2 tips exit $?"
$PY map_flexibility.py $COMMON --name "$NAME" --desc "$DESC" > $ROOT/analysis_flex.out 2>&1; M "m2 flex exit $?"
$PY behaviour_affordance.py record --root $ROOT --seeds $ALL --epoch $LAST --out $ROOT/analysis/aff_records --parallel 4 > $ROOT/analysis_aff.out 2>&1; M "m2 aff record exit $?"
$PY affordance_page.py --root $ROOT/analysis/aff_records --out $ROOT/analysis --seeds $ALL --id $ID --source aff --parallel 2 \
  --name "$NAME" --desc "$DESC" --date $(date +%F) --sigma 3 --maps 'ema 1' >> $ROOT/analysis_aff.out 2>&1; M "m2 aff page exit $?"
$PY affordance_verify.py --dir $ROOT/analysis/aff_records --entry $ROOT/analysis/artifact/aff/entry.json >> $ROOT/analysis_aff.out 2>&1; M "m2 aff verify exit $?"
M "m2 ACTIVE ANALYSES DONE"
stage $S former; M "m2 FORMER DONE"
$PY plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures --only 5 6 > $ROOT/fig567.out 2>&1
gain $S; M "m2 GAIN DONE"
wait_m1 "m1 GAIN DONE"
ST=$K/yoked/${ID}_m1stage; mkdir -p $ST
ssh -o BatchMode=yes mind1 "cd $ROOT && $PY -c \"import sqlite3;s=sqlite3.connect('runs.db');d=sqlite3.connect('/tmp/${ID}_m1.db');s.backup(d)\""
rsync -a mind1:/tmp/${ID}_m1.db $ST/runs.db; rsync -a mind1:$ROOT/runs_media $ST/
for s in 105 106 107 108 109; do rsync -a mind1:$ROOT/former_$s mind1:$ROOT/parasite_$s $ROOT/; done
$PY $K/merge_roots.py $ROOT $ST > $ROOT/merge.out 2>&1; M "m2 merged mind1 db (exit $?)"
$PY plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures --only 5 6 7 8 > $ROOT/fig567.out 2>&1; M "m2 FIGS 5-8 exit $?"
$PY plot_early_learning.py --db $ROOT/runs.db --out $ROOT/figures > $ROOT/fig9.out 2>&1; M "m2 FIG 9 exit $?"
CMD1="python launch_fig567.py --root $ROOT --seeds <100-104 on mind2, 105-109 on mind1> --epochs $EPOCHS --pretrain-epoch $LAST --stages parasite --max-parallel 5 ${OPTS[*]}"
CMD2="${CMD1/--stages parasite/--stages former}"
ROPT=(); for ((i=1; i<${#OPTS[@]}; i+=2)); do ROPT+=(--option "${OPTS[$i]}"); done
$PY sweep_report.py $COMMON --name "$NAME" --desc "$DESC" "${ROPT[@]}" --command "$CMD1" --command "$CMD2" \
  --note "seeds 100-104 trained on mind2, 105-109 on mind1; mind1 runs (with their gain values) copied to mind2 and its runs.db merged with merge_roots.py before Figs 5-9" \
  --note "code: grasp3t 430acba (match_incr_inv, goal_uniform_fallback on by default); replaces knorm2sigma3inv001, stopped after its active stage because seed 109 collapsed onto goal (0,0)" > $ROOT/report.out 2>&1
M "m2 report exit $?"; M "ALL DONE"
