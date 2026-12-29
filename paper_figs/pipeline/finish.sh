#!/bin/bash
# MAIN_HOST, started with the queues of machine.sh: copies the results of PEER_HOST and EXTRA_HOST while they run. Order: policy maps, demos and lab data as soon as the agents are trained; then each figure as soon as its own data are complete, cheapest first; Fig 8 and the numbers when the queues are done.
# Log runs/finish.log. Each finished step leaves runs/f/<step>.ok; the same command goes on from there.
source "$(dirname "$0")/config.sh"
F=$STUDY/runs/f; mkdir -p $F $OUT/tables; export NPROC=${NPROC:-12}
M(){ echo "$(date '+%F %T') $*" >> $STUDY/runs/finish.log; }
R="ssh -n $SSHO"; PEERS="$PEER_HOST $EXTRA_HOST"
state(){ if [ $1 = $MAIN_HOST ]; then tail -n 1 $STUDY/runs/queue.log; else $R $1 "tail -n 1 $PEER_STUDY/runs/queue.log" 2>/dev/null; fi; }
# one copy at a time per machine; the large trajectory tables stay where they were made (no step reads them)
pull(){ ( flock 9; rsync -a -e "ssh $SSHO" --exclude 'runs.db*' --exclude 'runs_media' --exclude '/figures' --exclude 'launch*' --exclude 'progress*' --exclude 'internal_trajectory_data*.csv' $1:$PEER_STUDY/runs/sweep/ $SWEEP/ &&
  rsync -a -e "ssh $SSHO" --exclude 'reset' --exclude 'ckpt' --exclude 'log' --exclude 'tmp_*' $1:$PEER_STUDY/analyses/ $AN/ ) 9> $STUDY/runs/pull_$1.lock; }
step(){ # step NAME command...: runs once
  local n=$1; shift; [ ! -f $F/$n.ok ] || return 0
  M "$n start"; "$@" > $F/$n.out 2>&1; local rc=$?
  [ $rc = 0 ] && touch $F/$n.ok; M "$n exit $rc"; return $rc; }
backup(){ # copies a peer database as one consistent file
  local h=$1 rel=$2 to=$3
  ssh -n $SSHO $h "cd $PEER_STUDY && python3 -c \"import sqlite3; d=sqlite3.connect('runs/copy.db'); sqlite3.connect('$rel').backup(d); d.close()\"" && rsync -a -e "ssh $SSHO" $h:$PEER_STUDY/runs/copy.db $to; }
merge(){ local h a st
  for h in $PEERS; do st=$STUDY/runs/stage_$h; mkdir -p $st
    pull $h && backup $h runs/sweep/runs.db $st/runs.db && rsync -a -e "ssh $SSHO" $h:$PEER_STUDY/runs/sweep/runs_media $st/ && $PY $PIPE/lib/merge_roots.py $SWEEP $st || return 1
    for a in pol comp polcomp sens; do mkdir -p $AN/reset/$h/$a; backup $h analyses/reset/$h/$a/runs.db $AN/reset/$h/$a/runs.db || return 1; done
  done; }
counts(){ local bad=0 n; chk(){ [ "$2" -ge "$3" ] && echo "$1 $2" || { echo "MISSING $1: $2 of $3"; bad=1; }; }
  chk active $(ls -d $SWEEP/parasite_*/simulations/*/storage/001499 | wc -l) 20; chk former $(ls -d $SWEEP/former_*/simulations/*/storage/001499 | wc -l) 20
  chk events $(ls $SWEEP/analysis/events_lost/*.json | wc -l) 420; chk entropy $(ls $AN/ent/mind2/rec_gray/*[0-9].npz | wc -l) 180
  chk goals $(ls $AN/goals/out | grep -c "^[a-z]*_[0-9]*_[0-9]*_[0-3].npz$") 1200; chk free $(ls $AN/emp/first_goal_*/free_*.npz | wc -l) 400; chk touch $(ls $AN/emp/first_goal_*/touch_*.npz | wc -l) 400
  chk tables $(ls $AN/goals/res_seed/*/*.csv | wc -l) 180
  chk runs $($PY -c "import sqlite3; print(sqlite3.connect('$SWEEP/runs.db').execute('select count(distinct name) from runs').fetchone()[0])") 40
  return $bad; }
# number of finished jobs whose names match, on the three machines
oks(){ local h; { ls $STUDY/runs/q; for h in $PEERS; do $R $h "ls $PEER_STUDY/runs/q"; done; } 2>/dev/null | grep -cE "^($1)\.ok$"; }
# until N jobs are finished, or the queues have ended without them
ready(){ until [ "$(oks "$1")" -ge $2 ] || [ -f $F/queues.end ]; do sleep 60; done; for h in $PEERS; do pull $h >> $F/pull.out 2>&1 || return 1; done; }
db(){ local h a st
  for h in $PEERS; do st=$STUDY/runs/stage_$h; mkdir -p $st
    backup $h runs/sweep/runs.db $st/runs.db && rsync -a -e "ssh $SSHO" $h:$PEER_STUDY/runs/sweep/runs_media $st/ && $PY $PIPE/lib/merge_roots.py $SWEEP $st || return 1
    for a in pol comp polcomp sens; do mkdir -p $AN/reset/$h/$a; backup $h analyses/reset/$h/$a/runs.db $AN/reset/$h/$a/runs.db || return 1; done
  done; }
maps(){ local s c n=0; mkdir -p $SWEEP/figures
  for s in $(seed_list); do c=$SWEEP/parasite_$s/simulations/parasite_$s/storage/001499
    nice $PY $CODE/src/policy_map_glyphs.py $c --out $SWEEP/analysis/policy_maps/seed_$s && cp $SWEEP/analysis/policy_maps/seed_$s/policy_map.png $SWEEP/figures/policy_map_seed_$s.png &&
      nice $PY $CODE/src/plot_policy_weights.py $c --out $SWEEP/figures/policy_weights_seed_$s.png --title "seed $s, agent, epoch 1499" || return 1; done; }
demos(){ mkdir -p $OUT/demos; capped 8G $PY $PIPE/lib/render_demos.py $SWEEP/analysis/demos_work $OUT/demos $SWEEP/figures $SEEDS; }
lab(){ capped 10G $PY $CODE/src/lab_export.py --root $SWEEP --seeds $SEEDS --epoch 1499 --out $OUT/lab --id $ID --name $ID --parallel 2; }
queues(){ local n h s
  while :; do
    n=0; for h in $MAIN_HOST $PEERS; do s=$(state $h); case $s in *"ALL DONE"*) n=$((n+1));; *"ENDED"*) M "$h: $s"; n=$((n+1));; esac; done
    [ $n -lt 3 ] || break
    # the user's desktop: half of the cores from 8 in the morning
    if [ $(date +%-H) -ge 8 ] && [ $(date +%-H) -lt 18 ] && [ ! -f $STUDY/runs/slots ]; then echo 8 > $STUDY/runs/slots; M "slots 8"; fi
    for h in $PEERS; do pull $h >> $F/pull.out 2>&1 || M "pull $h incomplete"; done
    sleep 300
  done; touch $F/queues.end; }
s(){ step $1 bash $PIPE/$1_*.sh; }
demo(){ [ -f $OUT/demo_choice/demo_choice.env ]; }
M "start $(git -C $CODE describe --always --dirty)"; rm -f $F/queues.end
cd $CODE/src
( ready 'parasite_[0-9]+' 20; step maps maps; ready '(demos|aff|r5s5)_[0-9]+' 60; step demos demos; step 09 bash $PIPE/09_choose_demo.sh
  if demo; then s 10; s 20; else M "no demo episode: 10, 20, 45 and 80 not run"; fi
  step lab lab; if demo; then NPROC=2 s 80; fi ) &
( ready '(gain|early|reset)_[a-z]+_[0-9]+' 240; step db db && step fig567 $PY plot_fig567.py --db $SWEEP/runs.db --out $SWEEP/figures && step early $PY plot_early_learning.py --db $SWEEP/runs.db --out $SWEEP/figures && { s 60; s 70; }
  ready 'free_[a-z]+_[0-9]+' 40; NPROC=4 s 40
  ready 'ent_[0-9]+' 20; NPROC=4 s 50
  ready 'events_[0-9]+' 20; s 30 ) &
queues
step merge merge || exit 1
step counts counts || exit 1
step join $PY $PIPE/lib/goals_join.py || exit 1
wait
if demo; then s 45; fi
s 47
M "FINISHED: $(ls $F/*.ok | wc -l) steps ok"
