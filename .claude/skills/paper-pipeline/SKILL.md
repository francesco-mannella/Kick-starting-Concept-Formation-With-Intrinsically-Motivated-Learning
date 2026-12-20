---
name: paper-pipeline
description: Run the whole gray-input study behind the paper - sweep, analyses, figures, export - by calling the scripts in paper_figs/pipeline. Use when asked to rerun or check the paper's data or figures, to rebuild a figure, or to run the gray sweep again.
---

# Paper pipeline

Scripts: `paper_figs/pipeline/`. Paths, machines and limits: `config.sh` (shell) and `lib/config.py`.
Figures 1 and 2 are hand-drawn and not covered. This skill does not edit paper text.

## Where things are
- Main machine mind2, peer mind1 (seeds 105-109), extra davide. From the desktop use `rssh <host> <scriptfile>`.
- Data: `$STUDY` = `~/tmp/kss/gray_study` on mind2.
  `runs/sweep` (20 runs and their analyses), `analyses/` (cached reset, empowerment, entropy), `rebuild/` (pipeline output),
  `figures/` (tables of the published figures; do not overwrite), `env.txt` (package versions), `MANIFEST.tsv`.
- Code: by default the repo holding the scripts. Override with `CODE=...`.

## Before any heavy step
1. `./usage.sh`: cores, load, memory on the three machines.
2. Start `./watch.sh` on mind2 in the background (`run_in_background`). It exits with `OVERLOAD <host>` when
   a machine passes the load limit (16 on mind2, 12 on mind1 and davide) or has under 6 G free. It kills nothing.
   On a warning: tell the user, lower `NPROC` for the next batch, start it again.
3. When the job ends, stop the watcher by its task id.
Batches already run under `capped` (systemd memory limit, niced). Do not run steps in parallel on one machine
without adding up their memory limits.

## Steps, in order

| step | makes | reads | recomputes when | time |
|---|---|---|---|---|
| `00_sweep.sh m1` on mind1, then `00_sweep.sh m2` on mind2 | runs, gains, sweep tables | nothing | always | about a day |
| `10_demo_policymap.sh` | Figs 3, 4 | `runs/sweep` | always | 1 min |
| `20_types.sh` | Fig 5 | `runs/sweep/analysis/aff_records` | always | minutes |
| `30_learning.sh` | Figs 6, S1 | checkpoints, `analysis/events_lost` | replays only if fewer than 210 results | 1-2 min; hours with replays |
| `40_empowerment.sh` | Fig 7 | `analyses/emp/mind2/out2` | missing chunks only | 1-2 min; many hours from empty |
| `50_entropy.sh` | Fig 8 | `analyses/ent/mind2/rec_gray` | missing records only | 1 min; tens of minutes from empty |
| `60_early.sh` | Fig 9 | sweep tables | always | seconds |
| `70_reset.sh` | Fig 10 | `analyses/reset/*` | only with `TRAIN=` | seconds; hours with training |
| `80_supp.sh` | Figs S2, S3 | checkpoints | always | 3 min |
| `report_numbers.sh` | values quoted in the text | all of the above | always | 10 s |
| `DOCS=<checkout> 90_export.sh` | copies figures into the paper | `rebuild/` | always | seconds |

Run 10-80 from `paper_figs/pipeline` on mind2. 70 needs 60; 30 comes before 80. Times are with cached results.
Figs 4 and 5 come out at twice the pixel size of the files now in the paper.

## Checks
- After each step: exit code 0, and compare the new figure in `rebuild/` with the one in the paper's `plots/`.
- Before export: compare `report_numbers.sh` output with `main.tex` and `supplementary.tex` by hand.
- The user cannot see images in the terminal: give a viewer, artifact or the path.
- Export and any commit or push: ask first.

## Running the sweep again
- Use a new `STUDY` folder; never train into the existing `runs/sweep`.
- Both machines need the same code, `OMP_NUM_THREADS=1` (set in `config.sh`) and ssh from mind2 to the peer.
- Smoke test: `STUDY=~/tmp/kss/smoke EPOCHS=20 SEEDS_MAIN=100-100 SEEDS_PEER=105-105`.
- Viewers, artifacts and settings of the sweep: skill `yoked-control`.

## Hand choices
- Fig 3: `DEMO_SEED=100 DEMO_ENV_SEED=317 DEMO_EPISODE=7 DEMO_GOAL=1`.
- Fig 4: 6 groups, colour variant 2. Fig 5: 8 types.
- Fig S3: replication 100.

## Replications and seeds
`SEEDS` (default `100-109`, also `100-109,110-119`) sets the replications used by steps 30-80 and
`report_numbers.sh`. Fig 3, Fig 5 and Figs S2e, S3 show replication 100.

## New replications merged with the current sweep
Request: "/paper-pipeline run a new sweep with seeds 110-119 in a separate study folder, then merge it with the
current gray sweep into a combined folder and redo steps 10-80 on all 20 replications".

    # on mind1, in paper_figs/pipeline
    STUDY=$HOME/tmp/kss/gray_s110 SEEDS_MAIN=110-114 SEEDS_PEER=115-119 ./00_sweep.sh m1
    # on mind2
    STUDY=$HOME/tmp/kss/gray_s110 PEER_STUDY=tmp/kss/gray_s110 SEEDS_MAIN=110-114 SEEDS_PEER=115-119 ./00_sweep.sh m2
    NEW=$HOME/tmp/kss/gray_s110 INTO=$HOME/tmp/kss/gray_combined ./05_merge.sh
    export STUDY=$HOME/tmp/kss/gray_combined SEEDS=100-119
    ./10_demo_policymap.sh; ./20_types.sh; ./30_learning.sh; ./40_empowerment.sh; ./50_entropy.sh; ./60_early.sh
    TRAIN=110-119 RESET_DIR=$STUDY/analyses/reset/s110 ./70_reset.sh
    ./80_supp.sh; ./report_numbers.sh

The new replications need their event replays, empowerment chunks, entropy records and reset training:
many hours. `05_merge.sh` copies about 30 GB and leaves both sources as they are.
