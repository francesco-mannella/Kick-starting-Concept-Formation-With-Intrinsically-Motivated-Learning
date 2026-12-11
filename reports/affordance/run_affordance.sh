#!/bin/bash
# usage: aff.sh NAME SEEDS PARALLEL
cd ~/tmp/kss/ln
case $1 in
  min) CODE=$PWD/code_noise_aff; ROOT=$PWD/fig567_grasp3t_min;;
  knorm) CODE=$PWD/code_yoked; ROOT=$PWD/yoked/knorm2sigma3;;
esac
PY=$HOME/venv3/bin/python
export PYTHONPATH=$CODE/src:$CODE/tools/box2dsim OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd $CODE/src
time $PY -B behaviour_affordance.py record --root $ROOT --seeds $2 --parallel $3 --out ~/tmp/kss/ln/affordance/$1
