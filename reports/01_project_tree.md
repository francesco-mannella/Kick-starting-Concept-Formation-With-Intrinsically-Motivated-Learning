# Project tree and state (condensed)

Branch at writing: `unsupervised_touch`. Paper: Mannella & Tummolini 2022, "Kick-starting concept formation with intrinsically motivated learning". Stack: Python, PyTorch, NumPy, pandas, scikit-learn, gymnasium + Box2D, wandb (optional), matplotlib/seaborn.

## Top level
`README.md`/`LICENSE.md` (original paper README, outdated flags), `docs/` (demo.gif, outdated dependency tree), `src/` (all code, about 36 files, 7.5k lines), `tools/box2dsim/` (local pip package, env `Box2DSimOneArmOneEye-v0`; `pip install -e`), `combs.json`/`old.json`/`test.json` (untracked grid-search scratch), `data/` and `src/data/` (untracked generated; `StoredGrip*.npy` required at runtime), `test` (symlink to `~/tmp/kss`).

## src/ by role
- **Model core:** `params.py` (flat `Parameters`, about 85 hyperparameters), `parameter_manager.py` (`-o KEY=VALUE`, hashing), `stm.py` (torch SOM `STM`/`SMSTM`, Gaussian neighbourhood, Adam), `SMController.py` (four SMSTMs + competence predictor: goal choice, noise, match, update, save/load), `SMPredict.py` (`SMPredictKDE` active), `SMAgent.py`/`GripAgent.py`/`Actuator.py` (policy `touch+joints+eye -> map -> params -> actions`), `GripMapping.py` (builds the input map), `SMEnv.py` (`SMEnvParasite` replays), `storage.py`.
- **Orchestration:** `SMMain.py` (about 2900 lines: `Main`, `SensoryMotorCircle`, `EpisodeRunner`, `run_episodes`, `train`, `train_parasite` (near-copy of `train`), `diagnose`, `evaluation_episodes`, MI/KMeans metrics, CLI), `grid_search.py` (hard-coded wandb project, `-t 55000`).
- **Post-processing:** `run_evaluation.py`, `run_postures.py` + `plot_postures.py`, `extract_goal_frame.py`, `single_demo.py`, `plot_gripmapping.py`, `plot_match_values.py`; shell `postprocess_simulations.sh` (latest), `extract_data.sh`, older `run_eval_and_posts.sh`, `run_simulations.sh`.
- **Plot helpers:** `SMGraphs.py` (`GraphManager` maps), `tplot.py`, `wplot.py` and `mkvideo.py` (unreferenced).
- **tools/box2dsim:** `Box2DSim_env.py` (gym env, rendering, saliency), `Simulator.py`, `JsonToPyBox2D.py`, `PID.py`, `models/*.json`.

## Data flow
`params.py -> SMMain.py (-o overrides) -> simulations/<name>/storage/<epoch>/{weights.npy, main.dump.npy, data.npy, trajectories.csv}, www/{*_map.png, comp_grid.npy, log.npy}, internal_trajectory_data.csv -> run_evaluation.py -> run_postures.py -> plot_postures.py`.

## Known issues found while reading
1. `run_episodes`: `[SensoryMotorCircle(...)] * batch_size` shares one object/counter across episodes (verify before changing; results depend on it).
2. `SMController.update` uses `np.bool` (breaks on old NumPy); `monte_carlo_episode_search` relies on monkeypatching `choose_policy_`.
3. `postprocess_simulations.sh` hard-codes the repo path; `diagnose` saves `main.dump` twice; `train` keeps all epochs in RAM and writes the trajectory CSV only at the end.
4. Dead code: `computeMatch`, `add_noise_to_vector_maintaining_norm`, `update_reentrant_connections`, `softmax`/`flt`, linear `SMPredict`, `wplot.py`, `mkvideo.py`, `run_policy_map.py`, `run_simulations.sh`.
5. `.gitignore` is the Python template; `.pyc` under `tools/` tracked; no tests or requirements file at the time.
