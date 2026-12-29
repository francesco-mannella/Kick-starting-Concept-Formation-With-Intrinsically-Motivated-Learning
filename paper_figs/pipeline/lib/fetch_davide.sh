#!/bin/bash
# on mind2: copies the goal replays and tables of davide until its queue has ended
source "$(dirname "$0")/../config.sh"
D=$PEER_STUDY; bad=0
get(){ rsync -a -e "ssh $SSHO" --exclude 'tmp_*' --exclude ckpt --exclude log davide:$D/analyses/goals/ $AN/goals/; }
mkdir -p $AN/goals
while :; do
  s=$(ssh -n $SSHO davide "tail -n 1 $D/runs/queue.log; kill -0 \$(cat $D/runs/queue.pid) 2>/dev/null && echo up; true") || s=
  case $s in *"ALL DONE"*) get && exit 0;; *ENDED*) get; exit 1;; *up) bad=0; get;; *) bad=$((bad+1));; esac
  [ $bad -lt 20 ] || exit 1
  sleep 60
done
