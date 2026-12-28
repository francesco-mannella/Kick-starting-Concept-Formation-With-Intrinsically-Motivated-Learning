#!/bin/bash
# Replays of steps 30 and 50 (events, entropy records), split like 00: PEER with "25_replays.sh m1" after its 00, then MAIN with "25_replays.sh m2".
# m1 replays SEEDS_PEER; m2 replays SEEDS_MAIN, copies the peer's files and replays what is still missing.
ROLE=${1:?m1 or m2}
source "$(dirname "$0")/config.sh"
LOG=runs/replays.log; ALL=$SEEDS; WAIT=${WAIT:-120}
EV=$SWEEP/analysis/events_lost; EN=$AN/ent/mind2/rec_gray
VERSION=$(git -C $CODE describe --always --dirty)
M(){ echo "$(date '+%F %T') $ROLE $*" | tee -a $STUDY/$LOG; }
# files, not exit codes, decide: per seed N_EVENT event files and N_ENT entropy records
missing(){ local s n=0; for s in $(SEEDS=$1 seed_list); do n=$((n + N_EVENT + N_ENT - $(ls $EV/*_${s}_*.json $EN/${s}_*[0-9].npz 2>/dev/null | wc -l))); done; echo $n; }
# the two replays run at the same time
one(){ local s=$1; shift; env REPLAY_ONLY=1 "$@" bash $PIPE/$s.sh >> $STUDY/runs/replays_$s.out 2>&1; local rc=$?; M "$s seeds $SEEDS exit $rc"; }
replay(){ local SEEDS=$1
  one 30_learning SEEDS=$1 NPROC=${NPROC_EV:-3} MEM=${MEM_EV:-8G} &
  one 50_entropy SEEDS=$1 NPROC_ENT=${NPROC_ENT:-2} MEM=${MEM_ENT:-6G} &
  wait; }
peer(){ ssh -n $SSHO $PEER_HOST "if grep -q 'm1 DONE' $PEER_STUDY/$LOG; then echo done; elif pgrep -f '[2]5_replays.sh m1|[a]ll.sh m1' > /dev/null; then echo running; else echo stopped; fi" 2>/dev/null || echo unreachable; }
finish(){ local n=$(missing $1); [ $n = 0 ] && M "DONE seeds $1" || { M "INCOMPLETE seeds $1: $n files missing, see runs/replays_*.out"; exit 1; }; }
mkdir -p $STUDY/runs

if [ $ROLE = m1 ]; then
  M "start $VERSION"; replay $SEEDS_PEER; finish $SEEDS_PEER; exit 0
fi

same_code(){ local v=$(ssh -n $SSHO $PEER_HOST "grep 'm1 start' $PEER_STUDY/$LOG | tail -1" 2>/dev/null); v=${v##* }
  [ -z "$v" ] || [ "$v" = "$VERSION" ] || { M "STOP: $PEER_HOST runs code $v, this is $VERSION"; exit 1; }; }
same_code
M "start $VERSION"; replay $SEEDS_MAIN
bad=0
while [ $bad -lt 5 ]; do st=$(peer); case $st in done) break;; running) bad=0;; *) bad=$((bad+1));; esac; sleep $WAIT; done
M "peer $st"; same_code
mkdir -p $EV $EN
get(){ rsync -a --ignore-existing -e "ssh $SSHO" $PEER_HOST:$PEER_STUDY/${1#$STUDY/}/ $1/; }
get $EV; get $EN
n=$(missing $ALL)
[ $n = 0 ] || { M "NOTE $n files missing after the copies, replayed here"; replay $ALL; }
finish $ALL
