#!/bin/bash
# on mind2: wait for the event re-evaluation, then start the reset runs on both machines
K=$HOME/tmp/kss/ln; B=$K/pilot_former_gfb
until grep -qE "EVENTS DONE|Traceback" $K/grounding/events.out; do sleep 60; done
if grep -q Traceback $K/grounding/events.out; then echo "$(date '+%F %T') event run failed, not launched" >> $B/pilot.log; exit 1; fi
ssh -o BatchMode=yes mind1 "tmux new-session -d -s reset 'bash $B/reset.sh 105-109 > $B/reset.out 2>&1'" || echo "$(date '+%F %T') mind1 launch FAILED" >> $B/pilot.log
bash $B/reset.sh 100-104 > $B/reset.out 2>&1
