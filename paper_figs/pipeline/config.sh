# every path and machine of the pipeline; override by exporting before a step
PIPE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:-$(cd "$PIPE/../.." && pwd)}
export STUDY=${STUDY:-$HOME/tmp/kss/gray_study}
SWEEP=$STUDY/runs/sweep
export SEEDS=${SEEDS:-100-109}
seed_list(){ local p; for p in ${SEEDS//,/ }; do seq ${p%-*} ${p#*-}; done; }
AN=$STUDY/analyses
OUT=$STUDY/rebuild
PY=${PY:-$HOME/venv3/bin/python}
MAIN_HOST=mind2
PEER_HOST=mind1
EXTRA_HOST=davide
PEER_STUDY=${PEER_STUDY:-tmp/kss/gray_study}
PEER_CODE=${PEER_CODE:-tmp/kss/ln/code_gray}
SSHO="-o BatchMode=yes -o ConnectTimeout=8"
MAX_LOAD_DESKTOP=${MAX_LOAD_DESKTOP:-12}
MAX_LOAD_MAIN=${MAX_LOAD_MAIN:-16}
MIN_FREE_G=${MIN_FREE_G:-6}
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim:$PIPE/lib
# capped MEM command...: run under a memory limit so a batch cannot take the machine down
capped(){ local m=$1; shift; systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 nice -n 5 "$@"; }
