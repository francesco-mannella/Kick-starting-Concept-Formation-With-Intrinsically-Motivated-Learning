#!/bin/bash
cd $HOME/tmp/kss/ln/gray/emp
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$HOME/tmp/kss/ln/code_gray/src:$HOME/tmp/kss/ln/code_gray/tools/box2dsim
cat jobs.txt | xargs -P 14 -L1 sh -c "$HOME/venv3/bin/python emp2.py $HOME/tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray \$1 \$0 \$2 4 150 out2 > logE_\$0_\$1_\$2.out 2>&1"
echo done > allE.done
