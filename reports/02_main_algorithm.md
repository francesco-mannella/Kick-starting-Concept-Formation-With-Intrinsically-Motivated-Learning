# Main algorithm (condensed)

Intrinsically motivated learning of a sensorimotor map by a 3-DoF arm + 2-DoF gripper interacting with one object (stretch x rotation x colour context). Variant "unsupervised_touch": match on touch and proprioception only (`modalities_weights=(0,1,1,0)`), goals picked from the visual map.

## Components
- Four SMSTMs on a 10x10 grid (`internal_size=100`): visual 300 inputs, touch 40, proprio 5, policy `75 x 5 = 375` (each prototype = a full parameter vector of the linear grip controller).
- Predictor `SMPredictKDE`: 100 expected competences (running mean of achieved max match per goal prototype).
- Agent: `action = tanh-clip([touch, joints[:5], eye] @ fixed_map @ policy_params)` with offsets (`policy_base_arm`, `policy_base`); the policy is written into the actuator every `action_steps` (5) steps.
- Env: Box2D, 200 steps/episode (`stime`), batch of 18 episodes per epoch, 3 contexts x 6 object configurations.

## Per-epoch loop (`Main.train`)
1. Build `batch_size` envs (seed = base + episode + epoch); contexts cycle 1,2,3.
2. `run_episodes` for 200 steps; derive `policy_ended` from `policy_changed`.
3. Competence: `comp_grid = tanh(decay * predictor.spread(goal_grid))`, global = mean; local = `tanh(local_decay * predicted competence of chosen goal)`; `global_incompetence = 1 - global`, `local_incompetence = global_incompetence * (1 - local)`.
4. Modulate by local incompetence x: `sigma = base_internal_sigma + (internal_sigma - base_internal_sigma) x`, `lr = base_lr + (max_lr - base_lr) x`.
5. `controller.update`; log; every `epochs_to_test` epochs `diagnose` (weights, `main.dump`, 18 zero-noise evaluation episodes, maps, demos). `TimeLimitsException` stops on wall-clock; rerun resumes from `main.dump.npy`.

## Inside a batch (`run_episodes`)
For `t = 1..stime`: update the policy, step the env (motor noise after `drop_first_n_steps=25`), store observations. Every `action_steps`: representations of the last 5 steps through each SMSTM (winner `p`, Gaussian `r` of width `base_internal_sigma`). After warm-up compute per-modality match `exp(-(d/match_sigma)^2)` (d = grid distance to the goal's winner), global match = weighted mean. Events (after warm-up + `policy_selection_steps` 25): touch match rose vs previous step AND global match exceeds the policy's running `max_match` by `match_incr_th`; `cum_match` counts events. When `cum_match >= cum_match_stop_th` the episode picks a new goal: visual representation of the last 25 steps weighted by predicted competence, projected to the policy map; policy = prototype at that point + Gaussian noise (std `base_policy_noise + (max_policy_noise - base) x local_incompetence`).

## Controller update
Samples = steps flagged by `mmask` (touch onset): touch, proprio and policy SMs updated with weights `goals * local_lr` and per-sample `local_sigma`; the visual SM on the 25 steps before each policy change. SMSTM step: winner by squared distance, Gaussian neighbourhood, loss = mean(radial x dist^2 x modulation), one Adam step. Re-entrant coupling (`external_radial_prop`) exists but `update_reentrant_connections` is never called. Predictor at the end of each segment with `max_match > 0`: `competence[goal] += predict_lr (max_match - competence[goal])`.

## Evaluation
18 types (6 objects x 3 contexts), zero policy noise, controller copy. Outputs: goal counts, per-step trajectories (posture, touch, winners, match, goal), success rate (>= 2 policies), touch frequency, MI between context, policy cluster, touch region and gripper cluster (KMeans k=10).

## Key parameters
`internal_sigma`, `base_internal_sigma`, `max_lr`/`base_lr`, `decay`/`local_decay`, `match_sigma`, `match_incr_th`, `cum_match_stop_th`, `max_policy_noise`, `policy_selection_steps`, `action_steps`, `epochs`, `epochs_to_test`.
