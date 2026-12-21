O="-o BatchMode=yes -o ConnectTimeout=8"
Q='echo "cores $(nproc) load$(uptime | sed "s/.*average//")"; free -g | awk "NR==2{print \"ram used \"\$3\" of \"\$2\" G, available \"\$7}"
ps -eo pcpu,rss,user,args --sort=-pcpu | awk "NR>1 && \$1>20{a=\$0; k=\"other\"; if(a~/events_run/)k=\"events\"; else if(a~/emp2.py/)k=\"empowerment\"; else if(a~/ent_(record|stats)/)k=\"entropy\"; else if(a~/reset|launch_fig567|SMMain|gain_offline/)k=\"reset\"; else if(a~/multiprocessing|spawn_main/)k=\"pool worker\"; else {n=split(\$4,p,\"/\"); k=\"other:\"p[n]}; c[k]++; u[k]+=\$1; m[k]+=\$2} END{for(k in c) printf \"  %s: %d processes, %.1f cores, %.1f G\n\", k, c[k], u[k]/100, m[k]/1048576}"'
date +%T
echo "== mind2"; bash -c "$Q"
for h in mind1 davide; do echo "== $h"; ssh -n $O $h "$Q"; done
