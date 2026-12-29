#!/bin/bash
# on mind2: copies the goal replays and tables of davide until all are here (davide starts after the active training, and again for the formers)
source "$(dirname "$0")/../config.sh"
D=$PEER_STUDY; bad=0
get(){ rsync -a -e "ssh $SSHO" --exclude 'tmp_*' --exclude ckpt --exclude log davide:$D/analyses/goals/ $AN/goals/; }
mkdir -p $AN/goals/out
while :; do
  s=$(ssh -n $SSHO davide "tail -n 1 $D/runs/queue.log; kill -0 \$(cat $D/runs/queue.pid) 2>/dev/null && echo up; true") || s=
  case $s in *"ALL DONE"*|*ENDED*|*up) get;; esac
  n=$(ls $AN/goals/out | grep -cE '^[a-z]+_[0-9]+_000(050|100|250)_[0-3].npz$'); t=$(ls $AN/goals/res_seed/*/000{050,100,250}_*.csv 2>/dev/null | wc -l)
  [ $n -lt 720 ] || [ $t -lt 60 ] || exit 0
  case $s in *up) bad=0;; *) bad=$((bad+1));; esac
  [ $bad -lt 360 ] || exit 1
  sleep 60
done
