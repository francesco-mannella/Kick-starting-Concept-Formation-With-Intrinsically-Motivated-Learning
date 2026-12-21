#!/bin/bash
export MPLBACKEND=agg OMP_NUM_THREADS=1
K=$HOME/tmp/kss/ln; C=$K/code_gray; export PYTHONPATH=$C/src:$C/tools/box2dsim
P=$HOME/venv3/bin/python
cd $K/gray/bump && $P bump.py > bump.out 2>&1 && $P cross.py > cross.out 2>&1 && $P rho.py > all.out 2>&1; echo "bump $?" > done
cd $K/gray/seq && cp $K/gray/emp/emp2.py . && for s in $(seq 100 109); do echo $s; done | xargs -P 4 -I{} sh -c "$P seqrun.py {} > run_{}.out 2>&1" && $P seqan.py > seqan.out 2>&1 && $P seqan2.py > seqan2.out 2>&1; echo "seq $?" > done
