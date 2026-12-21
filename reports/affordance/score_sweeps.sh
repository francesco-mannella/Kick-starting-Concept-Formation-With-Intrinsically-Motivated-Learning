#!/bin/bash
# on mind2: score every past sweep from its saved recordings; entries land in ~/tmp/kss/ln/aff_page/entries
cd ~/tmp/kss/ln
K=$PWD; A=$K/aff_page
export PYTHONPATH=$K/code_aff/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
meta() { $HOME/venv3/bin/python -c "import json,sys;print(next(s for s in json.load(open('$A/gallery.json'))['sweeps'] if s['id']==sys.argv[1])[sys.argv[2]])" "$1" "$2"; }
run() { # id seeds outdir args...
  local id=$1 seeds=$2 out=$3; shift 3
  echo "$(date +%T) start $id"
  $HOME/venv3/bin/python -B $K/code_aff/src/affordance_page.py --id $id --seeds $seeds --out $out --parallel 10 \
    --name "$(meta $id name)" --desc "$(meta $id desc)" --meta $A/gallery.json --inputs $K/affordance/min "$@" > $A/$id.out 2>&1 || echo "FAILED $id"
  mkdir -p $A/entries/$id && cp -r $out/artifact/aff/. $A/entries/$id/
}
run min 100-109 $A/min --source aff --root $K/affordance/min
for id in knorm2sigma3mfix knorm2sigma3 prunep2sigma3 prunep2sigma03; do run $id 100-109 $K/yoked/$id/analysis --source records --root $K/yoked/$id; done
run sig1ema1prune01 100-109 $A/sig1ema1prune01 --source records --root $A/sig1ema1prune01
run fix 100-109 $A/fix --source lab --lab lrfxN --root $A/lab
run sig3 100-109 $A/sig3 --source lab --lab lrsf3N --root $A/lab
run ema1 100-109 $A/ema1 --source lab --lab lrem1N --root $A/lab
run swema1 200-209 $A/swema1 --source lab --lab swem1N --root $A/lab
echo "$(date +%T) ALL"
