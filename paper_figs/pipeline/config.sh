# every path and machine of the pipeline; override by exporting before a step
PIPE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:-$(cd "$PIPE/../.." && pwd)}
: "${STUDY:?export STUDY=<study folder>}"
export STUDY
# name of the sweep in reports, pages and temporary files
ID=${ID:-knorm2sigma3inv001gfbgraydup}
SWEEP=$STUDY/runs/sweep
# trained and replayed on MAIN_HOST and on PEER_HOST
SEEDS_MAIN=${SEEDS_MAIN:-100-109}; SEEDS_PEER=${SEEDS_PEER:-110-119}
export SEEDS=${SEEDS:-100-119}
seed_list(){ local p; for p in ${SEEDS//,/ }; do seq ${p%-*} ${p#*-}; done; }
AN=$STUDY/analyses
# runs with checkpoints at epochs 10-40 (Fig 7): the sweep saves them (snapshot_every=10); older sweeps need a rerun of their first 60 epochs
EARLY_RUNS=${EARLY_RUNS:-$SWEEP}
OUT=$STUDY/rebuild
PY=${PY:-$HOME/venv3/bin/python}
# demo of Figs 3, 4, 5, S1, S3e and S4: exported values, else the choice of 09_choose_demo.sh; S3_EP (episode of Fig S4) may be added to that file
if [ -z "$DEMO_SEED" ] && [ -f $OUT/demo_choice/demo_choice.env ]; then . $OUT/demo_choice/demo_choice.env; fi
export DEMO_SEED DEMO_ENV_SEED DEMO_EPISODE DEMO_GOAL S3_EP
need_demo(){ : "${DEMO_SEED:?run 09_choose_demo.sh, or export the demo choice}"; }
MAIN_HOST=mind2
PEER_HOST=mind1
EXTRA_HOST=davide
# empowerment replays (step 40) sent from MAIN_HOST to other machines by 26_emp_extra.sh, as host:seeds:processes; empty: none.
# They start when the active runs end, while mind1 and mind2 train the formers; cnr (server) is a desktop, so few processes
EMP_EXTRA_HOSTS=${EMP_EXTRA_HOSTS-davide:100-106,110-116:14 cnr:107,117,118:4}
EMP_EXTRA=$(for h in $EMP_EXTRA_HOSTS; do h=${h#*:}; echo ${h%:*}; done | paste -sd,)
# goal replays (step 45) shared by MAIN_HOST (NPROC processes) with these machines, as host:processes; empty: MAIN_HOST only
GOAL_HOSTS=${GOAL_HOSTS-$PEER_HOST:12 $EXTRA_HOST:14}
# relative to the peer's home
PEER_STUDY=${PEER_STUDY:-${STUDY#$HOME/}}
SSHO="-o BatchMode=yes -o ConnectTimeout=8"
MAX_LOAD_DESKTOP=${MAX_LOAD_DESKTOP:-12}
MAX_LOAD_MAIN=${MAX_LOAD_MAIN:-16}
MIN_FREE_G=${MIN_FREE_G:-6}
export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$CODE/src:$CODE/tools/box2dsim:$PIPE/lib
# capped MEM command...: run under a memory limit so a batch cannot take the machine down
capped(){ local m=$1; shift; systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 nice -n 5 "$@"; }
