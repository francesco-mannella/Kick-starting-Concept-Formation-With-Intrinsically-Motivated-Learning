K=$HOME/tmp/kss/ln; ROOT=$K/gray/pilot; CODE=$K/code_gray; PY=$HOME/venv3/bin/python
source $K/gray/opts.sh
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim
cd $CODE/src
$PY launch_fig567.py --root $ROOT --seeds 100-101 --epochs 500 --stages parasite "${OPTS[@]}" > $ROOT/launch.out 2>&1
echo "exit $?" >> $ROOT/launch.out
