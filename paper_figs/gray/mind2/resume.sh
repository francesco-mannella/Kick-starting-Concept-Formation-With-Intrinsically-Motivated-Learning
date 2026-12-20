#!/bin/bash
cd $HOME/tmp/kss/ln/gray
nice -n 5 bash reset/resume_early.sh 100-104 > reset/resume.out 2>&1 &
( export MPLBACKEND=agg OMP_NUM_THREADS=1 PYTHONPATH=$HOME/tmp/kss/ln/code_gray/src:$HOME/tmp/kss/ln/code_gray/tools/box2dsim
  cd events && nice -n 5 $HOME/venv3/bin/python events_run5.py >> events.out 2>&1 && touch ev.done ) &
wait
