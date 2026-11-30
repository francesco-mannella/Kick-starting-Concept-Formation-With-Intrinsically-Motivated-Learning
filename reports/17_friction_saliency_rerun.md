# Friction and saliency: Figs 5-7 sweeps, seeds 0-9 and a rerun on seeds 100-109 (condensed)

## Setup
5-output amplitude-8 champion on v3 (block_rms, rbf_block, tanh, gain 3, anchored winners, ema, touch_gate), 1500 epochs, eval every 50. Friction = `obj_damping=20.0 obj_friction=2.0` (movable and controllable objects); saliency = `saliency=True sal_gamma=3 sal_kappa=1 sal_temp=1.0`. Window epochs 1000-1500, paired by seed; "real" = |z| > 2 over 10 seeds and (success) >= 0.05. Former loads the parasite's final weights (`--pretrain-epoch 1499`; older sweeps used epoch 1000, so former rows are not paired with them). Scripts `src/sweeps/` (`run_fig567_*_nosal.sh`, `r2_chain.sh`, `r2_condition.sh`, `r2_score.py`, `stats_friction.sh`); results `~/tmp/kss/fig567_*`; full output `~/tmp/kss/r2_scores.txt`.

## Round 1, seeds 0-9 (friction vs none, no saliency)
Agent success +0.045 (se 0.072, n.s.); agent touch +0.08 (z 4.3); former success +0.36 (z 3.4); former touch +0.165 (z 7.3); former MI ctx-policy -0.09; alignment unchanged. Saliency off raised agent MI ctx-policy by about 0.10 (z 3); with friction parasite success 0.12 -> 0.56 (z 4.3).

## Round 2, seeds 100-109, 2x2 (`fig567_r2_{base,fric,sal,fricsal}`), mean over seeds
| | no-fric/no-sal | no-fric/sal | fric/no-sal | fric/sal |
|---|---|---|---|---|
| agent alignment | 0.614 | 0.635 | 0.661 | 0.612 |
| agent success | 0.740 | 0.727 | 0.711 | 0.760 |
| agent MI ctx-policy | 0.906 | 0.866 | 0.899 | 0.776 |
| agent touch | 0.157 | 0.162 | 0.217 | 0.220 |
| parasite success | 0.271 | 0.256 | 0.267 | 0.303 |
| former success | 0.520 | 0.376 | 0.540 | 0.696 |
| former touch | 0.115 | 0.086 | 0.155 | 0.206 |
| stuck formers (< 0.3) of 10 | 3 | 4 | 4 | 1 |
Paired contrasts with |z| > 2: friction (no sal) agent alignment +0.047 (z 2.4), agent touch +0.060 (3.3); friction with sal: agent MI ctx-policy -0.090 (-3.7), agent touch +0.059 (2.8), former success +0.320 (3.6), former touch +0.120 (4.2); saliency with friction: agent alignment -0.049 (-3.0), MI ctx-policy -0.123 (-4.3), former MI -0.078 (-3.0). All success contrasts for the agent |z| < 1.
Counterfactual (agent, epoch 1499), constant-mean success cost: +0.038 / +0.019 / +0.079 / +0.049 (swap and shuffle about 0); by context 3: +0.011 / +0.003 / +0.139 / +0.047.

## Reading
- Replicated: friction raises agent touch (+0.06; +0.08 in round 1).
- Not replicated: any friction/saliency effect on agent success; the parasite success jump (0.56 then, 0.27 now); friction effect on former success without saliency (+0.36 then, +0.02 now).
- One-pair effects (former success/touch with friction + saliency, MI changes, alignment +-0.05) have opposite signs across rounds: treat as seed noise.
- Context-3 constant-policy cost larger with friction (pooled about +0.09 vs +0.02, z about 1.4, n.s.).
- Parasite success comes from its own policy map in a real env (`diagnose`, suffix `_par`) and tracks its touch frequency (r 0.8-0.99), not the agent's.
- Per-seed spread is large (agent success SD 0.12-0.2, former 0.3-0.4): only effects of about 0.15 are resolved with 10 seeds.
