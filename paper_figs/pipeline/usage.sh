#!/bin/bash
# usage.sh: cores, load, memory and busy processes of every machine
STUDY=${STUDY:-none}; source "$(dirname "$0")/config.sh"
Q='echo "cores $(nproc --all) load$(uptime | sed "s/.*average//")"; free -g | awk "NR==2{print \"ram used \"\$3\" of \"\$2\" G, available \"\$7}"
ps -eo pcpu,rss,args --sort=-pcpu | awk "NR>1 && \$1>20{a=\$0; k=\"other\"; if(a~/events_run/)k=\"events\"; else if(a~/emp2.py/)k=\"empowerment\"; else if(a~/ent_(record|stats)/)k=\"entropy\"; else if(a~/reset|launch_fig567|SMMain|gain_offline/)k=\"training or gain\"; else if(a~/multiprocessing|spawn_main/)k=\"pool worker\"; c[k]++; u[k]+=\$1; m[k]+=\$2} END{for(k in c) printf \"  %s: %d processes, %.1f cores, %.1f G\n\", k, c[k], u[k]/100, m[k]/1048576}"'
date +%T
echo "== $MAIN_HOST"; bash -c "$Q"
for h in $PEER_HOST $EXTRA_HOST; do echo "== $h"; ssh -n $SSHO $h "$Q"; done
