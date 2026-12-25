#!/bin/bash
# Empowerment replays (step 40) of the EMP_EXTRA_HOSTS seeds on those hosts, run on MAIN_HOST: waits for their active runs here, sends code and checkpoints, copies the chunks back. Log: runs/emp_extra.log
source "$(dirname "$0")/config.sh"
[ -n "$EMP_EXTRA_HOSTS" ] || exit 0
L=$STUDY/runs/emp_extra.log; mkdir -p $STUDY/runs
M(){ echo "$(date '+%F %T') $*" >> $L; }
EM=$AN/emp/mind2/out2; XS=${STUDY#$HOME/}; WAIT=${WAIT:-120}
count(){ local s; for s in $(SEEDS=$1 seed_list); do ls $EM/emp2_${s}_*.npz 2>/dev/null; done | wc -l; }
ck(){ echo parasite_$1/simulations/parasite_$1/storage/$(printf %06d $2)/main.dump.npy; }
host(){ local X=$1 S=$2 P=$3 s e N=$((N_EMP * $(SEEDS=$2 seed_list | wc -l)))
  [ $(count $S) -lt $N ] || { M "$X done: all $N chunks already here"; return; }
  ready(){ for s in $(SEEDS=$S seed_list); do [ -f $SWEEP/$(ck $s $LAST) ] || return 1; done; }
  until ready; do sleep $WAIT; done
  M "$X start $(git -C $CODE describe --always --dirty), seeds $S, $P processes"
  ssh -n $SSHO $X "mkdir -p $XS/runs/sweep" && rsync -a --delete -e "ssh $SSHO" $CODE/ $X:$XS/code/ &&
    (cd $SWEEP && rsync -aR -e "ssh $SSHO" $(for s in $(SEEDS=$S seed_list); do for e in $(upto 50 100 250 500 1000); do ck $s $e; done; done) $X:$XS/runs/sweep/) ||
    { M "$X FAILED: copy"; return; }
  # tmux: a job left in the background by ssh keeps the connection open on davide
  ssh -n $SSHO $X "cd $XS/code/paper_figs/pipeline && tmux new -d -s emp_extra 'LAST=$LAST STUDY=\$HOME/$XS SEEDS=$S REPLAY_ONLY=1 NPROC=$P MEM=$((2 * P + 4))G nice -n 10 bash 40_empowerment.sh > \$HOME/$XS/emp_extra.out 2>&1'" ||
    { M "$X FAILED: start"; return; }
  sleep 30
  # pgrep exit 1: finished; any other failure of ssh: try again
  while :; do ssh -n $SSHO $X "pgrep -f '[4]0_empowerment.sh' > /dev/null"; [ $? = 1 ] && break; sleep $WAIT; done
  mkdir -p $EM; rsync -a --ignore-existing -e "ssh $SSHO" $X:$XS/analyses/emp/mind2/out2/ $EM/
  local n=$(count $S); [ $n -ge $N ] && M "$X done: $n of $N chunks" || M "$X FAILED: $n of $N chunks back, see $X:$XS/emp_extra.out"
}
for h in $EMP_EXTRA_HOSTS; do IFS=: read X S P <<< "$h"; host $X $S $P & done
wait
n=$(count $EMP_EXTRA); N=$((N_EMP * $(SEEDS=$EMP_EXTRA seed_list | wc -l))); M "FINISHED: $n of $N chunks"
