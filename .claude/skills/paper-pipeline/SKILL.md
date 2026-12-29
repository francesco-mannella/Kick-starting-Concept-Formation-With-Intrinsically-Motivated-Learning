---
name: paper-pipeline
description: Run the whole gray-input study behind the paper - sweep, analyses, figures, export - by calling the scripts in paper_figs/pipeline. Use when asked to rerun or check the paper's data or figures, to rebuild a figure, or to run the gray sweep again.
---

# Paper pipeline

Scripts: `paper_figs/pipeline/`. Paths, machines and limits: `config.sh` (shell) and `lib/config.py`.
Figures 1 and 2 are hand-drawn and not covered. This skill does not edit paper text.

## Where things are
- Main machine mind2 (seeds 100-109), peer mind1 (seeds 110-119), extra davide. From the desktop use `rssh <host> <scriptfile>`.
- Data: `$STUDY` on mind2; it has no default, export it before every step (`export STUDY=$HOME/tmp/kss/<name>`).
  `runs/sweep` (40 run folders and their analyses), `analyses/` (cached reset, empowerment, entropy), `rebuild/` (pipeline output).
- Old studies, trained without `predictor_dup_mean` and with the old global competence kernel (border nodes weighted too much, `decay` 5): `gray_study` (seeds 100-109) and `gray_combined` (seeds 100-119, the figures
  of the paper before the new sweep). Never write into them or merge them with runs of the present code,
  and analyse them only with the old code (mind2 `~/tmp/kss/pipeline_code`): a loaded checkpoint takes the kernel of the code that loads it.
- Code: the repo holding the scripts (override with `CODE=...`). On each machine use a clean clone of `main` at the same commit.

## Before any heavy step
1. `./usage.sh`: cores, load, memory on the three machines.
2. Start `./watch.sh` on mind2 in the background (`run_in_background`). It exits with `OVERLOAD <host>` when
   a machine passes the load limit (16 on mind2, 12 on mind1 and davide) or has under 6 G free. It kills nothing.
   On a warning: tell the user, lower `NPROC` for the next batch, start it again.
3. When the job ends, stop the watcher by its task id.
Batches already run under `capped` (systemd memory limit, niced). Do not run steps in parallel on one machine
without adding up their memory limits.
Step 45 (Fig 8, Fig S2) also runs on the `GOAL_HOSTS` of `config.sh` (host:processes): `lib/goals_split.py` sends code and checkpoints from
mind2 and copies the results back, log `runs/goals_split.log`. `GOAL_HOSTS=` keeps it on mind2.

## Steps, in order

| step | makes | reads | recomputes when | time |
|---|---|---|---|---|
| `00_sweep.sh m1` on mind1, then `00_sweep.sh m2` on mind2 | runs, gains, sweep tables | nothing | always | about a day |
| `09_choose_demo.sh` | demo choice of Figs 3, 4, 5, S1, S2, S4e, S5 (`rebuild/demo_choice/`) | `runs/sweep/analysis` | always; missing inputs only | minutes |
| `10_demo_policymap.sh` | Figs 3, 4 (visual and policy maps), S1 (policy maps of agent and parasite) | `runs/sweep`, demo choice | always | 1 min |
| `20_types.sh` | Fig 5 | `runs/sweep/analysis/aff_records` (its `event_t` ends the first goal), demo choice | always | minutes |
| `25_replays.sh` | nothing itself: the replays of 30 and 50, split over mind1 and mind2, run at the same time | `runs/sweep` | missing files only | not timed without the empowerment replays |
| `30_learning.sh` | Figs 6, S3 | checkpoints, `analysis/events_lost` | replays only if a seed has not 21 results | 1-2 min; hours with replays |
| `40_empowerment.sh` | Fig 7 (I(C;E), I(G;E)), table of the control over the object | `analyses/emp/first_goal_agent`, `first_goal_par`, checkpoints at epochs 10-40 (`EARLY_RUNS`) | missing free runs only | 1 min; about 30 min from empty (400 runs, 12 at a time) |
| `45_goals.sh` | Figs 8, S2 | `analyses/goals/out` (1200 files, 2.7 GB), checkpoints of agents and formers at 50-1499 | missing replays only; a table only if a replay of its epoch is newer (delete `analyses/goals/res` after a change of `goals_analyse.py`) | 10 min; about 225 CPU-hours from empty |
| `50_entropy.sh` | Fig S6 | `analyses/ent/mind2/rec_gray` | missing records only | 1 min; tens of minutes from empty |
| `60_early.sh` | Fig 9 | sweep tables | always | seconds |
| `70_reset.sh` | Fig 10 | `analyses/reset/*` | trains only with `TRAIN=` | seconds; hours with training |
| `80_supp.sh` | Figs S4, S5 | checkpoints, demo choice | always | 3 min |
| `report_numbers.sh` | values quoted in the text | all of the above | always | 10 s |
| `47_paper_numbers.sh` | every value quoted in the text, with its test; writes `groups_table.csv`, `cg_match.csv` and `policy_variance.csv` in `rebuild/tables` | all of the above, 45 included | always | 15 s |
| `DOCS=<checkout> 90_export.sh` | copies figures into the paper | `rebuild/` | always | seconds |

Run 09-80 from `paper_figs/pipeline` on mind2. 70 needs 60; 30 comes before 80; 45 needs the formers.
Older sweeps have no checkpoints at epochs 10-40: rerun their first 60 epochs (same weights at 50) and run 40 with `EARLY_RUNS=<that rerun>`. In a new study 70 needs `TRAIN=100-119` the first time. Times are with cached results.
Figs 4 and 5 come out at twice the pixel size of the files now in the paper.

## Checks
- Figures depend on the matplotlib version: all machines have 3.11.0 (2026-12-23); same data with 3.10.9 give other pixels.
- After each step: exit code 0, and compare the new figure in `rebuild/` with the one in the paper's `plots/`.
- Before export: compare the output of `report_numbers.sh` and `47_paper_numbers.sh` with `main.tex` and `supplementary.tex` by hand.
- The user cannot see images in the terminal: give a viewer, artifact or the path.
- Export and any commit or push: ask first.

## Running the sweep again
Settings: `OPTS` in `00_sweep.sh` (gray input, `predictor_dup_mean=True`, `decay=6.0`, `snapshot_every=10`: weights also every 10 epochs, without evaluation, for Fig 7), seeds 100-119, 1500 epochs. Always a new `STUDY` folder.
The visual map learns only at match events, from the one frame that selected the goal (no switch; studies before this rule used all 25 frames).

Whole pipeline, one call per machine (log `runs/all.log`, outputs `runs/all_<step>.out`); steps by hand as below.

    STUDY=$HOME/tmp/kss/<new> ./all.sh m1      # mind1: 00, reset training of its seeds, 25
    STUDY=$HOME/tmp/kss/<new> ./all.sh m2      # mind2: 00, 09-20, reset training, 25, 30, 40, 50-80, report, 45, 47

Set `ID` (default in `config.sh`), and `NAME` and `DESC` in `00_sweep.sh`, if the settings change.

    # on mind1, in paper_figs/pipeline of its clone
    export STUDY=$HOME/tmp/kss/<new>
    ./00_sweep.sh m1 && ./25_replays.sh m1
    # on mind2
    export STUDY=$HOME/tmp/kss/<new>
    ./00_sweep.sh m2
    ./09_choose_demo.sh        # look at the candidates, then continue
    ./25_replays.sh m2         # waits for mind1, copies its files, replays here what is missing
    ./10_demo_policymap.sh; ./20_types.sh; ./30_learning.sh; ./40_empowerment.sh; ./50_entropy.sh; ./60_early.sh
    TRAIN=100-119 ./70_reset.sh
    ./80_supp.sh; ./report_numbers.sh; ./45_goals.sh; ./47_paper_numbers.sh

- `25_replays.sh` is optional: without it 30 and 50 replay everything on mind2. It decides by file
  counts (per seed 21 event files, 9 entropy records), logs in `runs/replays.log`, and stops if the two
  machines run different commits. Processes on each machine: events 3, entropy records 2.
- `SEEDS_MAIN` (100-109) and `SEEDS_PEER` (110-119) must be contiguous, main first.
- Both machines need `OMP_NUM_THREADS=1` (set in `config.sh`) and ssh from mind2 to the peer.
- Smoke test of 00: `STUDY=$HOME/tmp/kss/<new smoke folder> EPOCHS=20 SEEDS_MAIN=100-100 SEEDS_PEER=101-101` on both machines. Steps 09-80 read
  epoch 1499 and cannot be tested with fewer epochs.
- Viewers, artifacts and settings of the sweep: skill `yoked-control`.

## Hand choices
- Demo: 09 keeps segments with at most 10 connected policy regions (9 groups) and ranks them by pursuit score, then policy-map silhouette
  (rule of the Supplement), and writes it to `rebuild/demo_choice/demo_choice.env`, which 10, 20 and 80 read; edit the file, or export
  `DEMO_SEED DEMO_ENV_SEED DEMO_EPISODE DEMO_GOAL`, to use another. Redo the choice for every new sweep.
- Fig S5: `demo_gray.py` takes, in the first (largest) cluster of Fig S4e, the episode whose final postures differ most; to fix another one add `S3_EP=<n>` to the same file.
- Old study `gray_combined`: `DEMO_SEED=118 DEMO_ENV_SEED=307 DEMO_EPISODE=8 DEMO_GOAL=3 S3_EP=50`.
- `C` and `G`: 9 groups each. Fig 5: 8 types.
- `E`, `T` and the final posture are read during the first goal: from step 50 to the end of the block of 5 steps with the first match event, or to step 150. `T` is resampled to 20 points (`first_goal` in `ent_stats.py`).
- `E` of Fig 7 is the region (9, plus no contact) of the trained active agent's touch map at the first contact (`touch_effect.py`, column `E` = `map_first` of `rebuild/emp/touch_E_epochs.csv`). The kind of contact (none, touch, fingertip, grasp; `ige.py`, `touch_CG.csv`) is in the supplement.
  The free runs save their touch (`touch_<seed>_<epoch>.npz`); step 40 runs again those of older studies, which have only `free_*.npz`.
  Not cut: events lost with another movement (step 30), the imposed goals (45), the goal sequences (80) and the types of the demo choice (09).
  Studies made before this rule have uncut runs in `analyses/emp/free_agent` and `free_par`; step 40 does not read them.

## Replications and seeds
`SEEDS` (default `100-119`; lists such as `100-109,115-119` also work) sets the replications used by steps 09-80 and
`report_numbers.sh`. Figs 3, 4, 5, S1, S2, S4e and S5 show the replication of the demo choice.

## Adding replications to a finished study
Only for runs of the same code and settings. Train the new seeds in their own `STUDY` (with `SEEDS_MAIN`, `SEEDS_PEER`), then:

    STUDY=<finished study> NEW=<study of the new seeds> INTO=<new combined folder> ./05_merge.sh
    export STUDY=<new combined folder> SEEDS=<all seeds>

then 09-80 as above, with `TRAIN=<new seeds>` for 70. `05_merge.sh` copies about 30 GB and leaves both sources as they are.
