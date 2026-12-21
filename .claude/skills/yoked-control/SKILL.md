---
name: yoked-control
description: Run a complete yoked-control sweep (active agent with its yoked agent, then former-yoked; formerly "parasite/active/former") with all post-analyses, artifact updates and Figs 5-7 and 9. Use when asked for a yoked-control or parasite sweep.
argument-hint: [id] [KEY=VALUE options] [seeds] [epochs] [machine]
---

Request: $ARGUMENTS

"Yoked" is the name for what the code calls `parasite` (run folders, flags and metric keys keep `parasite`).

Code: always the main branch, whatever the session's working directory. Locally, `src/`, `reports/` and every other relative path below mean `/home/fmannella/Dropbox/Projects/current/Kick-starting-Sources/.claude/worktrees/main/...`; on a remote machine, a clone of main. Before launching, check that the checkout is on `main` and has no uncommitted changes in `src/` or `tools/`.

## Settings

Take these from the request. Ask only for the condition options if none are given.

| setting | default |
|---|---|
| condition options (`-o KEY=VALUE`) | none: must be given, or confirmed as the params.py defaults (the gray sweep: 24x24 gray retina, `grasp3t`, sigma 3, EMA maps, with the predictor fix `predictor_dup_mean`) |
| `ID` (JavaScript identifier), `NAME`, `DESC` | derived from the condition |
| `SEEDS` (a range) | `100-109` |
| `EPOCHS` (both stages) | `1500` |
| former start | end of the yoked training: checkpoint `EPOCHS-1` |
| machine | local |

Do not set `cti_measures=True`: it makes training about four times longer. The match gain is computed after training (section 3). String values need quotes: `-o 'obj_set="grasp3t"'`. A binary retina also needs `-o 'visual_gray=False'`. Options of sweeps older than 2026-12-21 were written against other defaults: compare the parameters printed in `sim.log` with the old run before calling it a repetition.

From `src/`:

    export PYTHONPATH=$PWD:$PWD/../tools/box2dsim
    ROOT=experiments/yoked/$ID
    LAST=$((EPOCHS-1))
    COMMON="--root $ROOT --out $ROOT/analysis --seeds $SEEDS --epoch $LAST --id $ID --parallel 2"

Each evaluation process takes about 4 GB: raise `--parallel` only if the machine has the memory. Map/flexibility takes about 16 minutes per pair of seeds.

On a remote machine use the SSH rule of CLAUDE.md and only folders the user allowed there; copy the analysis outputs back before publishing.

Training takes hours: run it in the background; progress is in `$ROOT/progress.txt`.

## Viewer

Open it by default, right after the first launch, unless the request says not to. It is read-only. From `src/`, in a detached session on the machine that holds the runs:

    python localwandb_server.py --db $ROOT/runs.db --figures $ROOT/figures --port 8080

- Remote (Tailscale host): run it under `tmux` there and keep the default `--host 127.0.0.1`; on `runpod` (userspace Tailscale) it is then reachable at `http://<tailnet-ip>:8080/`. Check the URL answers before giving it.
- Local: a server started inside the sandbox cannot be reached by the browser. Ask before starting it outside the sandbox, or give the user the command to type with `!`.

Give the URL when it is up and in the final answer.

## 1. Active stage (with the yoked agent)

    python launch_fig567.py --root $ROOT --seeds $SEEDS --epochs $EPOCHS --stages parasite <options>

Stop and report if any seed fails. Then run all of the following.

Size effect:

    python size_effect.py export --root $ROOT --run 'parasite_{seed:03d}' --seeds $SEEDS --epoch $LAST --out $ROOT/analysis/size_effect --policy intact --tag $ID
    python size_effect.py analyze --out $ROOT/analysis/size_effect
    python size_effect.py summary --out $ROOT/analysis/size_effect

Policy demos, policy maps, tip kinematics, map/flexibility:

    python policy_demos.py --sweep $ROOT --work $ROOT/analysis/demos_work --out $ROOT/analysis/demos --seeds $SEEDS --epoch $LAST --parallel 2
    # fails with "no attribute 'episode'" when no segment qualifies as a demo: record it as a note and continue
    for s in $(seq ${SEEDS%-*} ${SEEDS#*-}); do
      n=$(printf parasite_%03d $s)
      python policy_map_glyphs.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/analysis/policy_maps/seed_$s
    done
    # the viewer lists only files directly in $ROOT/figures: copy demos and policy maps there
    mkdir -p $ROOT/figures
    for f in $ROOT/analysis/demos/*.gif; do [ -e "$f" ] && cp "$f" $ROOT/figures/demo_${f##*/}; done
    for d in $ROOT/analysis/policy_maps/seed_*; do cp $d/policy_map.png $ROOT/figures/policy_map_${d##*/}.png; done
    for s in $(seq ${SEEDS%-*} ${SEEDS#*-}); do
      n=$(printf parasite_%03d $s)
      python plot_policy_weights.py $ROOT/$n/simulations/$n/storage/$(printf %06d $LAST) --out $ROOT/figures/policy_weights_seed_$s.png --title "seed $s, agent, epoch $LAST"
    done
    python tip_kinematics.py $COMMON --name "$NAME" --desc "$DESC"
    python map_flexibility.py $COMMON --name "$NAME" --desc "$DESC"

Affordance analyses: the arm movements of the 360 perturbed episodes are sorted into movement types, scored against what the agent sees, touches and the object cell, and swapped between episodes (about 30 minutes for 10 seeds):

    python behaviour_affordance.py record --root $ROOT --seeds $SEEDS --epoch $LAST --out $ROOT/analysis/aff_records --parallel 4
    python affordance_page.py --root $ROOT/analysis/aff_records --out $ROOT/analysis --seeds $SEEDS --id $ID --source aff --parallel 2 \
      --name "$NAME" --desc "$DESC" --date $(date +%F) --sigma <internal_sigma> --maps <adam, or 'ema <map_ema_eta>'>
    python affordance_verify.py --dir $ROOT/analysis/aff_records --entry $ROOT/analysis/artifact/aff/entry.json

## 2. Update the artifacts and the layout lab

Publish as soon as the active-stage analyses end; do not wait for the former stage or the match gain. With a detached pipeline, check for that point and publish then.

| page | url | local output |
|---|---|---|
| Tip kinematics analyses | https://claude.ai/artifact/F5Erzu7svW33S9z2am5SCW | `$ROOT/analysis/artifact/tip` |
| Map and flexibility analyses | https://claude.ai/artifact/9Zwi48e3P7qncZMqkHYy7L | `$ROOT/analysis/artifact/map` |
| Behaviour-first affordance measure | https://claude.ai/artifact/JuK5sukfXx2LhMku8i1jf5 | `$ROOT/analysis/artifact/aff` |
| TopAlign · Grasp3 Layout Lab | https://claude.ai/artifact/MJV3CNrthcF3A7TuE65JGP | `$ROOT/analysis/artifact/lab` |
| Sweep gallery | https://claude.ai/artifact/S7ZmmoKDhTxiomfJ8AT9oa | `$ROOT/analysis/artifact/gallery` |

For the tip, map and affordance pages: download the live `data.json` (`read_file` with `paths`), run `python artifact_merge.py <data.json> <entry.json> --date YYYY-MM-DD` (the day of the last checkpoint, as the gallery's `--date`; the tip and map entries carry no date and the merge stops without it), then `publish_files` in patch mode with `data.json` and the new `f/*.png`. The merge stores the name as `YYYY-MM-DD · $NAME`: use the same `$NAME` on all five pages, the lab included, so every page shows the same dated name.

For the lab: download the live `index.html`, run

    python lab_export.py $COMMON --name "$NAME" --index <downloaded index.html>

then publish `index.html` and the new `traj/*.json` in patch mode.

For the gallery, add whatever exists among Figs 5-7 and 9, policy demos, grasp demos and, per seed, the final policy map, policy weights and visual, proprio and touch maps (`www/` of each run). Run it from `src/` on a machine with ffmpeg:

    CK=$ROOT/$(printf parasite_%03d ${SEEDS%-*})/simulations/$(printf parasite_%03d ${SEEDS%-*})/storage/$(printf %06d $LAST)
    python gallery_export.py --id $ID --name "$NAME" --desc "$DESC" --date $(date -r $CK/weights.npy +%F) \
      --sigma <internal_sigma> --maps <adam, or 'ema <map_ema_eta>'> --prune <policy_prune> --kind sweep --seeds $SEEDS \
      --figures $ROOT/figures --runs $ROOT --out $ROOT/analysis/artifact/gallery
    # a pilot without the former stage: --kind pilot; weights over training, if made: --wfigs <dir> --wprefix <prefix>

Download the live `data.json` (`read_file` with `paths`), run `python artifact_merge.py <data.json> $ROOT/analysis/artifact/gallery/entry.json`, then `publish_files` in patch mode with `data.json`, `p/$ID.json` and `t/$ID.webp` (same paths). Each sweep is two files, a media pack and a thumbnail strip, because a version holds at most 512 files; a pack must stay under 32 MiB (the script warns above 30). Rerun the export and republish after the former stage and again after the match gain, so Figs 5-7 and 9 are in the gallery; the entry with the same id is replaced.

Never remove existing sweeps or files. The three scripts were rebuilt from the published pages, so definitions can differ from the older entries (switch small/large deviation thresholds 10/30 deg; no toward/away, node-moved or proprio-out-of-range values; no p values against MIN). Say so in the new sweep's `DESC`.

## 3. Former stage

The match gain of the active stage only reads its saved checkpoints, so start it in the background together with the former stage (6 workers next to the 5 training runs):

    python gain_offline.py --root $ROOT --seeds $SEEDS --every 250 --stages parasite --parallel 6 > $ROOT/gain_parasite.out 2>&1 &
    python launch_fig567.py --root $ROOT --seeds $SEEDS --epochs $EPOCHS --pretrain-epoch $LAST --stages former <options>
    wait

Draw Figs 5 and 6 as soon as this stage ends, so the viewer shows them without waiting for the match gain:

    python plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures --only 5 6

Figs 5, 6 and 7 have four panels: alignment, success, success above a null policy (own success minus success with the prototypes of the used nodes shuffled among them, 3 draws), and the fraction of the gain lost with a donor of another type multiplied by the fraction of episodes with an event, so a seed without events scores 0 (from the match gain step). `launch_fig567.py` also draws every figure when a stage ends, so the last two panels of Figs 5-7 are empty until the match gain has run: say so if asked.

Then the match gain at the event from the saved checkpoints: each run is evaluated with its own movements, with a donor of the same type and with a donor of another type (about 9 minutes per checkpoint for the active stage, with its two controllers, agent and yoked, on one core each; a worker takes about 1.5 GB, so on a 16-core, 30 GB machine use 12 workers). `--skip-done` skips the checkpoints already in runs.db, such as the active-stage ones computed during the former stage, or those of an interrupted run. Redraw all of Figs 5-7, with their variants fig6_noagent and fig7_noagent (no `--only`, or these stay at the 5-seed, gain-less drawing of the stage end):

    python gain_offline.py --root $ROOT --seeds $SEEDS --every 250 --parallel 12 --skip-done
    python plot_fig567.py --db $ROOT/runs.db --out $ROOT/figures

Then Fig 9, early learning of agent and former (epochs 0-500): success, fraction of steps in contact, and epochs to reach success 0.8 per seed. The early values come from the checkpoints every 50 epochs (eval_early_* keys, a few minutes per checkpoint and controller); the match gain step already wrote them at epochs 0, 250 and 500, which `--skip-done` skips:

    python gain_offline.py --root $ROOT --seeds $SEEDS --every 50 --early 500 --parallel 12 --skip-done
    python plot_early_learning.py --db $ROOT/runs.db --out $ROOT/figures

After each of the drawings, rerun `gallery_export.py` and republish the gallery entry (section 2).

## 4. Sweep specification report

Always write it, also when the sweep stopped early:

    python sweep_report.py $COMMON --name "$NAME" --desc "$DESC" \
      --option '<KEY=VALUE>' --command '<launch command as executed>' --note '<failed seed, skipped step or deviation>'

Repeat `--option` for every condition option, `--command` for both launches and `--note` as needed. Run it on the machine that holds the runs. It writes `reports/yoked_control/$ID.md`, with every parameter of both stages. Do not commit it without asking.

## Final answer

Failed seeds, skipped steps, the report path, the figure folder and the artifact links.
