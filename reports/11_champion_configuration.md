# The champion configuration: algorithm, parameters and evidence (condensed)

2026-10-27 to 29, branch `speed_cheap_wins`. Builds on reports 02, 09, 10. Numbers = epochs 800-999 of 1000-epoch runs, mean of seeds 0-2. Full original in `~/tmp/kss/backup_notes/memory_reports_2026-11-30.tgz`.

## 1. Summary
1. Best configuration = all-maps anchored set of report 09 sec 9 + contact gate (`touch_gate=True`). Versus the same set without the gate: success 0.89 vs 0.77 (seed SD 0.04 vs 0.11), top-3 eta2 0.51 vs 0.33, posture eta2 0.31 vs 0.25, constant-mean success 0.77 vs 0.56.
2. Twelve variants on top (selection thresholds, stricter success, tighter match width, noise confined to prototype/reachable directions, output-space update, per-node baseline, lower amplitude): none beats the gate in success and specificity together. `both` (`policy_update_baseline` + `policy_noise_reach_k`) is the only one where policy content matters for success, at a cost of 0.15 success; experimental only.
3. No configuration yields shape- or rotation-dependent policies (stretch/rotation eta2 at null; swap cost 0-0.1). "Optimal" = best of the tested set, 3 seeds.

## 2. Algorithm (loop of report 02, four differences)
1. Match on touch and proprio only (`modalities_weights=(0,1,1,0)`), arithmetic mean of `exp(-d^2/sigma^2)`.
2. Contact gate: touch match = 0 when touch input is zero (`SMController.computeMatchSimple`, `ss_contact`); without it the near-zero touch prototype matched on 58% of non-contact steps (control seed 2).
3. Anchored winners on all maps (`policy_winner=map_winner='anchored'`); policy map EMA (`policy_ema_eta` 0.05), sensory maps Adam.
4. Actuator v3: RBF block encoding (touch, joints, eye), `block_rms`, touch gain 3, 75 hidden, tanh, 375 weights. Executed policy = prototype + noise SD `base_policy_noise + (max_policy_noise - base) x local_incompetence`.
Event rule unchanged: touch match rises and global match exceeds the policy's running max by `match_incr_th` 0.001; one event ends a policy (`cum_match_stop_th` 1.0); success = at least two policy changes.

## 3. Parameters (`-o`)
`grip_map_name='data/StoredGripActuatorMap_v3'`, `grip_norm_name='data/StoredGripActuatorNorm_v3'`, `grip_input_norm='block_rms'`, `grip_encoding='rbf_block'`, `grip_out_fn='tanh'`, `grip_touch_gain=3.0`, `policy_winner='anchored'`, `policy_update='ema'`, `map_winner='anchored'`, `touch_gate=True`. Unchanged defaults that matter: `internal_size` 100, `batch_size` 18, `stime` 200, `action_steps` 5, `match_sigma` 1.5, `internal_sigma` 10, `base_lr` 0.005, `max_lr` 1.0, `policy_params_amplitude` 8.0 (later 0.07), `base_policy_noise` 0.01, `max_policy_noise` 20, `map_update='adam'`. All probe parameters default off (`touch_incr_th`, `policy_update_min_match`, `policy_update_min_mod_match`, `policy_noise_subspace_k`, `policy_noise_floor`, `policy_output_space`, `policy_noise_reach_k`, `policy_update_baseline`).

## 4. Evidence
| Group | W eta2 | top-3 | posture | MI | success | swap | constant |
|---|---|---|---|---|---|---|---|
| control (no gate) | 0.072 | 0.33 | 0.25 | 0.51 | 0.77 | 0.79 | 0.56 |
| champion (gate) | 0.099 | 0.51 | 0.31 | 0.59 | 0.89 | 0.88 | 0.77 |
| stricter (match_incr 0.1 / touch_incr 0.1) | | | | | 0.58 / 0.69 | | |
| selection 0.6 | 0.010 | 0.16 | 0.06 | 0.22 | 0.78 | 0.66 | 0.66 |
| mod0.5 | 0.020 | 0.15 | 0.06 | 0.37 | 0.39 | 0.43 | 0.33 |
| sigma0.8 | 0.026 | 0.24 | 0.22 | 0.24 | 0.85 | 0.85 | 0.84 |
| subnoise10 | 0.082 | 0.18* | 0.25 | 0.51 | 0.81 | 0.78 | 0.74 |
| outspace | 0.027 | 0.38 | 0.32 | 0.34 | 0.78 | 0.74 | 0.75 |
| amp 0.1 | 0.122 | 0.49 | 0.34 | 0.59 | 0.82 | 0.83 | 0.77 |
| amp 0.03 | 0.081 | 0.48 | 0.35 | 0.56 | 0.89 | 0.87 | 0.87 |
| reach15 | 0.203 | 0.53 | 0.29 | 0.53 | 0.65 | 0.64 | 0.43 |
| base | 0.120 | 0.45 | 0.30 | 0.55 | 0.86 | 0.79 | 0.51 |
| both | 0.148 | 0.48 | 0.13 | 0.62 | 0.74 | 0.66 | 0.32 |
*biased by construction.
- Gate is the only change improving success and specificity together (weight eta2 inside seed spread; top-3, success, constant success outside).
- Strict rules, update thresholds, tight width starve the policy map (prototype norm 8-18 vs 33-34, noise share 1.0). Lower amplitude leaves the gate's numbers unchanged; at 0.03 the constant policy equals the learned one.
- `both`: intact minus constant success 0.21/0.58/0.46 per seed (gate 0.10/0.05/0.22), swap cost 0.01-0.16, but success 0.74, posture eta2 0.13, effective noise share not lower (0.75-0.88). Partial hint.

## 5. What carries the result
Executed policies are 88-99% noise around the prototype (0.65-0.94 in the 5-d effective output); relevant part about 15 x 5 = 75 dims. Match depends on the effective output weakly and nonlinearly (RF R2 0.02-0.19; report 10). Success depends on sign pattern and posture far more than on policy content.

## 6. Recommendation
Use the champion of sec 3 as baseline, compare with `~/tmp/kss/gate_long`; `touch_gate` default only after user confirmation (later done, see memory `current-champion-config`); keep `both` experimental; call a change a gain only if swap/constant cost exceeds the seed spread, stretch/rotation eta2 exceed p95, and success >= 0.89 minus spread.

## 7. Limitations
3 seeds (SD of eta2 0.04, of constant success 0.31); probes on the gate base, one setting each; mean hides failures (reach15 seed 2 0.47; mod0.5 seed 1 0.16). Open: whether aligned prototypes separate by shape/rotation, morphological change (freeing fingers, contact-pattern matching), actuator redesign (touch magnitude lost by sum-to-one normalisation).

## 8. Reproduction
```
python src/launch_conditions.py --conditions <conditions.json> --root <dir> --seeds 0,1,2 -p 5 --epochs 1000 --epochs-to-test 50
python src/policy_stats.py --storage <run>/simulations/<run>/storage --epochs 800,850,900,950,999 --counterfactual --out <stats>
```
Conditions as `~/tmp/kss/gate_long/conditions.json`. Data `~/tmp/kss/{gate_long, strict_probe, select_probe, align_probe, outspace_probe, sat_probe, reach_probe}`; scripts `~/tmp/kss/signal_analysis/`; GIFs `gate_long/demos/gifs`, `reach_probe/demos/`. Probe params committed to `2444566`; `policy_output_space`, `policy_noise_reach_k`, `policy_update_baseline` and `green_demos.py` options uncommitted.
