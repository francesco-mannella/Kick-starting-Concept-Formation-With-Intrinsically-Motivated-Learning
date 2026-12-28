#!/bin/bash
# prints every value quoted in the paper, with its test; needs all the steps before it
source "$(dirname "$0")/config.sh"
set -e
for t in groups_table cg_match policy_variance; do capped ${MEM:-20G} env NPROC=${NPROC:-10} $PY $PIPE/lib/$t.py; done
$PY -W ignore $PIPE/lib/paper_numbers.py
