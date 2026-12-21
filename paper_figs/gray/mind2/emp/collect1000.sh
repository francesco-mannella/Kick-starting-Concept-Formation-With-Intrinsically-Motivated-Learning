#!/bin/bash
cd $HOME/tmp/kss/ln/gray/emp
O="-o BatchMode=yes -o ConnectTimeout=8"
until ssh -n $O mind1 'test -e tmp/kss/ln/gray/emp/e1000_m1.done' && ! pgrep -f "python emp2.py .*gfbgray [0-9]+ 1000 " >/dev/null; do sleep 120; done
rsync -a -e "ssh $O" "mind1:tmp/kss/ln/gray/emp/out2/emp2_*_001000_*.npz" out2/
n=$(ls out2/emp2_*_001000_*.npz | wc -l); echo files $n
[ $n = 40 ] && echo done > e1000.done
