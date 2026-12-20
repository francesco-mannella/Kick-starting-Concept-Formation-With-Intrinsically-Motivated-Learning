#!/bin/bash
# prints the values behind the numbers quoted in the paper
source "$(dirname "$0")/config.sh"
$PY $PIPE/lib/report_numbers.py
