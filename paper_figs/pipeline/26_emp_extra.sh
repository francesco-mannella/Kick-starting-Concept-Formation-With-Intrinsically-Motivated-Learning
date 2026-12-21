#!/bin/bash
# Empowerment replays (step 40) of the EMP_EXTRA seeds on EXTRA_HOST, run on MAIN_HOST: waits for their active runs here, sends code and checkpoints, copies the chunks back. Log: runs/emp_extra.log
source "$(dirname "$0")/config.sh"
[ -n "$EMP_EXTRA" ] || exit 0
L=$STUDY/runs/emp_extra.log; mkdir -p $STUDY/runs
M(){ echo "$(date '+%F %T') $*" >> $L; }
EM=$AN/emp/mind2/out2; X=$EXTRA_HOST; XS=${STUDY#$HOME/}; WAIT=${WAIT:-120}
export SEEDS=$EMP_EXTRA
count(){ local s; for s in $(seed_list); do ls $1/emp2_${s}_*.npz 2>/dev/null; done | wc -l; }
N=$((24 * $(seed_list | wc -l)))
[ $(count $EM) -lt $N ] || { M "DONE: all $N chunks already here"; exit 0; }
ck(){ echo parasite_$1/simulations/parasite_$1/storage/$(printf %06d $2)/main.dump.npy; }
ready(){ local s; for s in $(seed_list); do [ -f $SWEEP/$(ck $s 1499) ] || return 1; done; }
until ready; do sleep $WAIT; done
M "start $(git -C $CODE describe --always --dirty), seeds $SEEDS on $X"
ssh -n $SSHO $X "mkdir -p $XS/runs/sweep" && rsync -a --delete -e "ssh $SSHO" $CODE/ $X:$XS/code/ &&
  (cd $SWEEP && rsync -aR -e "ssh $SSHO" $(for s in $(seed_list); do for e in 50 100 250 500 1000 1499; do ck $s $e; done; done) $X:$XS/runs/sweep/) ||
  { M "FAILED: copy to $X"; exit 1; }
# tmux: a job left in the background by ssh keeps the connection open on this host
ssh -n $SSHO $X "cd $XS/code/paper_figs/pipeline && tmux new -d -s emp_extra 'STUDY=\$HOME/$XS SEEDS=$SEEDS REPLAY_ONLY=1 NPROC=${NPROC_X:-14} MEM=${MEM_X:-26G} bash 40_empowerment.sh > \$HOME/$XS/emp_extra.out 2>&1'" ||
  { M "FAILED: start on $X"; exit 1; }
sleep 30
# pgrep exit 1: finished; any other failure of ssh: try again
while :; do ssh -n $SSHO $X "pgrep -f '[4]0_empowerment.sh' > /dev/null"; [ $? = 1 ] && break; sleep $WAIT; done
mkdir -p $EM; rsync -a --ignore-existing -e "ssh $SSHO" $X:$XS/analyses/emp/mind2/out2/ $EM/
n=$(count $EM); [ $n -ge $N ] && M "DONE: $n of $N chunks" || M "FAILED: $n of $N chunks back from $X, see $X:$XS/emp_extra.out"
