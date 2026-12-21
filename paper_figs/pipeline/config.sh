# every path and machine of the pipeline; override by exporting before a step
PIPE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:-$(cd "$PIPE/../.." && pwd)}
: "${STUDY:?export STUDY=<study folder>}"
export STUDY
# name of the sweep in reports, pages and temporary files
ID=${ID:-knorm2sigma3inv001gfbgraydup}
SWEEP=$STUDY/runs/sweep
export SEEDS=${SEEDS:-100-119}
seed_list(){ local p; for p in ${SEEDS//,/ }; do seq ${p%-*} ${p#*-}; done; }
AN=$STUDY/analyses
OUT=$STUDY/rebuild
PY=${PY:-$HOME/venv3/bin/python}
# demo of Figs 3, 4, 5, S2e and S3: exported values, else the choice of 09_choose_demo.sh; S3_EP (episode of Fig S3) may be added to that file
if [ -z "$DEMO_SEED" ] && [ -f $OUT/demo_choice/demo_choice.env ]; then . $OUT/demo_choice/demo_choice.env; fi
export DEMO_SEED DEMO_ENV_SEED DEMO_EPISODE DEMO_GOAL S3_EP
need_demo(){ : "${DEMO_SEED:?run 09_choose_demo.sh, or export the demo choice}"; }
MAIN_HOST=mind2
PEER_HOST=mind1
EXTRA_HOST=davide
# relative to the peer's home
PEER_STUDY=${PEER_STUDY:-${STUDY#$HOME/}}
SSHO="-o BatchMode=yes -o ConnectTimeout=8"
MAX_LOAD_DESKTOP=${MAX_LOAD_DESKTOP:-12}
MAX_LOAD_MAIN=${MAX_LOAD_MAIN:-16}
MIN_FREE_G=${MIN_FREE_G:-6}
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim:$PIPE/lib
# capped MEM command...: run under a memory limit so a batch cannot take the machine down
capped(){ local m=$1; shift; systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 nice -n 5 "$@"; }
