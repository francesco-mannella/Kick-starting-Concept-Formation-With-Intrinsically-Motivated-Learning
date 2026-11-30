# Archive: early plans, speed work, run-time estimate (2026-10-16)

Compacts reports 03, 04, 06, 07, 08 (originals in git history, commit before this file; also in `~/tmp/kss/backup_notes/memory_reports_2026-11-30.tgz`).

## Speed (branch `speed_cheap_wins`, done)
Profile of 12 epochs (91.0 s): STM squared distances 14.4 s, touch-sensor loop 10 s, saliency filter 10 s, Box2D step 9.7 s. Rebuilding envs per epoch and KMeans metrics are not worth optimising.
Changes (3 files): `stm.py` distances as |x|^2 - 2xW + |w|^2; cached `radial2d` grid; one summed saliency convolution in `Box2DSim_env.filter`; built-in `sum` in `get_observation`. Result 91.0 -> 56.6 s (-38%); weights identical to the old code for 4 epochs (float32 rounding only). Motor noise now uses the controller's seeded RNG and KMeans `random_state=0`, so same-seed runs are reproducible.
Remaining hot spots: `Simulator.step` ~10 s, small `np.array` calls 3.1 s, `filter` 5.5 s, `fillPoly` 2 s. Structural options not done: parallel episodes, vectorised event loop.

## Run-time estimate (i7-7700K, OMP_NUM_THREADS=1)
Epoch 3.0 s plain, 3.4 s parasite; evaluation 3.9 s (7.8 s parasite). 8 parallel runs are 1.75x slower each (only +14% throughput over 4). 20 runs (10 parasite + 10 former): about 21 h CPU / 5.5-6 h wall (4 parallel) at 1000 epochs, about 31 h / 8-9 h at 1500. Uncertainty +-25%. Launch with `src/launch_experiment.py --root <dir> -p 8`; former runs load `parasite_NNN/.../storage/<epochs-1>/weights-parasite.npy`.

## Parked plans (never executed)
- Script rationalisation: seeded smoke run + checksum, `.gitignore` for data/outputs, remove committed `.pyc`, move `combs.json`/`old.json`/`test.json` to `experiments/`, one entry point, one place for paths.
- Checks: port `knowledgebase/stm_full_linear_ring.html` to a Python test (SGD vs Adam), test whether Adam cancels the `local_lr` modulation.
- Update the draft (18 episode types, match equation and width, predictor equation, argmax vs blended readout); optional: add contexts mid-training.
- Known bugs to confirm: `run_episodes` shares one counter across episodes (`[SensoryMotorCircle(...)] * batch_size`); `SMController.update` `cond_ind[i - 25 : i]` wraps for i < 25; `postprocess_simulations.sh` hard-coded path.
