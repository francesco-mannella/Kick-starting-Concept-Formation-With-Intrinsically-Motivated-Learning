# every path and machine of the pipeline; override by exporting before a step
PIPE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:-$(cd "$PIPE/../.." && pwd)}
: "${STUDY:?export STUDY=<study folder>}"
export STUDY
# name of the sweep in reports, pages and temporary files
ID=${ID:-shapes3big}
SWEEP=$STUDY/runs/sweep
# trained and replayed on MAIN_HOST and on PEER_HOST
SEEDS_MAIN=${SEEDS_MAIN:-100-109}; SEEDS_PEER=${SEEDS_PEER:-110-119}
# trained and replayed on each machine by machine.sh
SEEDS_mind1=100-104; SEEDS_mind2=105-112; SEEDS_live=113-119
# davide does no training (it rounds differently): it takes these jobs of all the replications, the others leave them out; mind2 collects them (lib/fetch_davide.sh)
SEEDS_davide=100-119; AWAY='(goals_[a-z]+_[0-9]+_(50|100|250)_|gtable_[0-9]+_(50|100|250)_|(goals_[a-z]+|gtable)_(10[5-9]|11[0-2])_(500|1499)_)'
export SEEDS=${SEEDS:-100-119}
seed_list(){ local p; for p in ${SEEDS//,/ }; do seq ${p%-*} ${p#*-}; done; }
AN=$STUDY/analyses
# runs with checkpoints at epochs 10-40 (Fig 7): the sweep saves them (snapshot_every=10); older sweeps need a rerun of their first 60 epochs
EARLY_RUNS=${EARLY_RUNS:-$SWEEP}
OUT=$STUDY/rebuild
PY=${PY:-$HOME/venv3/bin/python}
# demo of Figs 3, 4, 5, S1, S2, S4e and S5: exported values, else the choice of 09_choose_demo.sh; S3_EP (episode of Fig S5) may be added to that file
if [ -z "$DEMO_SEED" ] && [ -f $OUT/demo_choice/demo_choice.env ]; then . $OUT/demo_choice/demo_choice.env; fi
export DEMO_SEED DEMO_ENV_SEED DEMO_EPISODE DEMO_GOAL DEMO_STEPS S3_EP
need_demo(){ : "${DEMO_SEED:?run 09_choose_demo.sh, or export the demo choice}"; }
MAIN_HOST=mind1
PEER_HOST=mind2
EXTRA_HOST=live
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
# NOCAP: no systemd scope (local_queue.py checks the memory itself)
capped(){ local m=$1; shift; [ -z "$NOCAP" ] || { "$@"; return; }; systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 nice -n 5 "$@"; }
