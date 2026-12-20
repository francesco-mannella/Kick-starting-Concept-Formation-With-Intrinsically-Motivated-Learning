#!/bin/bash
# NEW=<study folder of the new sweep> INTO=<new folder> 05_merge.sh
# copies the current study into INTO and adds the new replications; both sources stay as they are
source "$(dirname "$0")/config.sh"
set -e
: "${NEW:?}" "${INTO:?}"
[ ! -e $INTO/runs ] || { echo "$INTO already holds a study"; exit 1; }
mkdir -p $INTO/runs/sweep $INTO/analyses
rsync -a $SWEEP/ $INTO/runs/sweep/
rsync -a $NEW/runs/sweep/parasite_* $NEW/runs/sweep/former_* $INTO/runs/sweep/
$PY $PIPE/lib/merge_roots.py $INTO/runs/sweep $NEW/runs/sweep
for d in analysis/events_lost figures; do mkdir -p $INTO/runs/sweep/$d; done
[ ! -d $NEW/runs/sweep/analysis/events_lost ] || rsync -a $NEW/runs/sweep/analysis/events_lost/ $INTO/runs/sweep/analysis/events_lost/
for d in emp ent reset; do [ ! -d $AN/$d ] || rsync -a $AN/$d $INTO/analyses/; done
for d in emp ent; do [ ! -d $NEW/analyses/$d ] || rsync -a $NEW/analyses/$d $INTO/analyses/; done
for d in $NEW/analyses/reset/*/; do [ ! -d $d ] || rsync -a $d $INTO/analyses/reset/new_$(basename $d)/; done
cd $CODE/src
$PY plot_fig567.py --db $INTO/runs/sweep/runs.db --out $INTO/runs/sweep/figures
$PY plot_early_learning.py --db $INTO/runs/sweep/runs.db --out $INTO/runs/sweep/figures
echo "merged into $INTO; run the steps with STUDY=$INTO SEEDS=<all seeds>, e.g. SEEDS=100-119"
