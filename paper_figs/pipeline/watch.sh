#!/bin/bash
# watch.sh: run on the main machine; exits with a warning when a machine is over its limits, kills nothing
STUDY=${STUDY:-none}; source "$(dirname "$0")/config.sh"
Q='echo $(cut -d" " -f1 /proc/loadavg) $(free -g | awk "NR==2{print \$7}")'
while true; do
  for h in $PEER_HOST $EXTRA_HOST $MAIN_HOST; do
    max=$MAX_LOAD_DESKTOP; [ $h = $MAIN_HOST ] && max=$MAX_LOAD_MAIN
    if [ $h = $MAIN_HOST ]; then v=$(bash -c "$Q"); else v=$(ssh -n $SSHO $h "$Q" 2>/dev/null); fi
    [ -n "$v" ] || { echo "$(date +%T) $h not reachable"; continue; }
    set -- $v
    if LC_ALL=C awk -v l=$1 -v a=$2 -v m=$max -v f=$MIN_FREE_G 'BEGIN{exit !(l>m || a<f)}'; then
      echo "$(date '+%F %T') OVERLOAD $h: load $1 (limit $max), free ${2} G (minimum $MIN_FREE_G)"; exit 2
    fi
  done
  sleep ${WATCH_EVERY:-180}
done
