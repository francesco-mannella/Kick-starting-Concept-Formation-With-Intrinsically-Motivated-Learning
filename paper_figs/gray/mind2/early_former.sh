K=$HOME/tmp/kss/ln; ID=knorm2sigma3inv001gfbgray; ROOT=$K/yoked/$ID; P=$K/yoked/$ID.pipeline.log; CODE=$K/code_gray
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim
eval "$(sed -n '/^OPTS=(/,/)$/p' $K/yoked/yk_$ID.sh)"
[ ${#OPTS[@]} -gt 30 ] && [[ "${OPTS[*]}" == *visual_gray=True* ]] || { echo "bad options"; exit 1; }
cd $CODE/src
$HOME/venv3/bin/python launch_fig567.py --root $ROOT --seeds 100-104 --epochs 1500 --pretrain-epoch 1499 --stages former --max-parallel 5 "${OPTS[@]}" >> $ROOT/launch_former_100-104.out 2>&1
echo "early former exit $?" >> $ROOT/launch_former_100-104.out
