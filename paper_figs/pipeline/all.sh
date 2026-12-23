#!/bin/bash
# Whole pipeline, one call per machine: PEER with "all.sh m1", then MAIN with "all.sh m2" (which also drives the EMP_EXTRA_HOSTS). Log: runs/all.log
ROLE=${1:?m1 or m2}
source "$(dirname "$0")/config.sh"
L=$STUDY/runs/all.log; mkdir -p $STUDY/runs
M(){ echo "$(date '+%F %T') $ROLE $*" >> $L; }
step(){ local n=$1; shift; "$@" > $STUDY/runs/all_$n.out 2>&1; local rc=$?; M "$n exit $rc"; return $rc; }
RESET_DONE="ALL DONE $SEEDS_PEER"
PEER_RESET=$PEER_STUDY/analyses/reset/s$SEEDS_PEER; PEER_L=$PEER_STUDY/runs/all.log

if [ $ROLE = m1 ]; then
  M start
  step 00 bash $PIPE/00_sweep.sh m1 || exit 1
  step 70train bash $PIPE/lib/reset_train.sh $SEEDS_PEER $AN/reset/s$SEEDS_PEER
  step 25 bash $PIPE/25_replays.sh m1
  M "ALL DONE"; exit 0
fi

M start
bash $PIPE/26_emp_extra.sh > $STUDY/runs/all_26.out 2>&1 &
step 00 bash $PIPE/00_sweep.sh m2 || exit 1
step 09 bash $PIPE/09_choose_demo.sh && { step 10 bash $PIPE/10_demo_policymap.sh; step 20 bash $PIPE/20_types.sh; }
# reset training first: the last check of 25 waits for the empowerment on the other hosts
step 70train bash $PIPE/lib/reset_train.sh $SEEDS_MAIN $AN/reset/s$SEEDS_MAIN
step 25 bash $PIPE/25_replays.sh m2 || exit 1
for s in 30_learning 40_empowerment 50_entropy 60_early; do step ${s%%_*} bash $PIPE/$s.sh; done
until ssh -n $SSHO $PEER_HOST "grep -q '$RESET_DONE' $PEER_RESET/pilot.log" 2>/dev/null; do
  ssh -n $SSHO $PEER_HOST "grep -q 'm1 70train exit' $PEER_L && ! grep -q '$RESET_DONE' $PEER_RESET/pilot.log" 2>/dev/null && { M "peer reset training ended without '$RESET_DONE'"; exit 1; }
  sleep 120; done
mkdir -p $AN/reset; rsync -a -e "ssh $SSHO" $PEER_HOST:$PEER_RESET $AN/reset/; M "pulled $PEER_HOST reset runs"
step 70 bash $PIPE/70_reset.sh
step 80 bash $PIPE/80_supp.sh
step report bash $PIPE/report_numbers.sh
step 45 bash $PIPE/45_goals.sh
M "ALL DONE"
