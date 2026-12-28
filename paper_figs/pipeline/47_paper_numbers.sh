#!/bin/bash
# prints every value quoted in the paper, with its test; needs all the steps before it
source "$(dirname "$0")/config.sh"
set -e
capped ${MEM:-20G} env NPROC=${NPROC:-10} $PY $PIPE/lib/groups_table.py
$PY -W ignore $PIPE/lib/paper_numbers.py
