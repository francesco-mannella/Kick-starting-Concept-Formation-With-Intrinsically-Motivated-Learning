# Actuator and policy-map learning: modifications, experiments and findings (condensed)

Period 2026-10-17 to 19. Branch `all_maps_anchored` (on `speed_cheap_wins` 7d29807). References: `knowledgebase/goal-formation.pdf`, `topological_alignment_formalization.html`. Full original in git history.

## 1. Summary
1. The original grip actuator is effectively open loop: output driven by eye position only, 99.9% of nonzero outputs clipped, a policy is one fixed 5-d action. Success 0.81 survives removing touch, posture and eye; shuffled, random or constant-mean policies reach 0.64-0.77.
2. Policy learning is dominated by noise (executed = prototype + noise SD about 11 vs parameter SD 1.1, amplitude 8): the nearest prototype of an executed policy is its source node 4-20% of the time; at most about one success per goal node per epoch.
3. Averaged update (EMA, eq. 9) with an anchored winner raises alignment, touch and correct-winner rate at unchanged success (500 ep, 6 seeds): alignment 0.493 vs 0.456, touch 0.163 vs 0.135, winner = goal 77% vs 63%.
4. Block-normalised encodings (RBF/WTA, tanh, touch gain 3) put all inputs into the output but do not beat the original actuator at 150 epochs; output saturation does not limit success (sign pattern matters). Whitened-subspace policy did not help.
5. Figs 5-7 (10 seeds, 1500 ep, improved config): parasite aligns as well as the agent (0.59 vs 0.59) but does not gain control (success 0.26 vs 0.79); the former parasite does not learn faster (success 0.6 at epoch 500 vs 50 for the agent).
6. Anchored winner on all maps: alignment 0.640 vs 0.592, context-policy MI +0.15, success equal, ctx-touch MI -0.02..0.03; but 4 of 10 former parasites fail to recover (success 0.04-0.16).
7. Stuck formers (seeds 0, 3, 6, 9): high imported competence (about 0.89) keeps noise and learning rate low, loaded policies hardly touch (touch 0.012 vs 0.062, mean cum match 0.12 vs 0.56), so the policy map gets no signal (moves 0.01 at epoch 51). Alignment measures agreement among maps, not ability to produce contact (the draft's dissociation). Correlational, 10 seeds.
8. One equation for all four maps (anchored + EMA on sensory maps too) lowers alignment (0.34 at rate 0.05, 0.46 at 0.2) and leaves 3-6 of 10 formers stuck; confounded with step size (Adam vs averaged update).

Terms: alignment = `grid_comp_mean` (mean tanh-scaled predicted competence over 100 goal nodes); active agent = agent of a `--parasite` run; former parasite = plain run started from the parasite's epoch-1000 weights.

## 2. Actuator parameters (all default to old behaviour; checked to 1e-8)
`grip_map_name` (input map 47 -> 75 hidden units, 3 blocks of 25), `grip_input_norm` none/block_rms, `grip_encoding` linear/wta_block/rbf_block, `grip_out_fn` clip/tanh, `grip_touch_gain`, `grip_basis_name`/`grip_policy_dim` (whitened PCA subspace, 27 of 75 comps for 99%). Maps: `grip_map_v2.py` (babbling data, balanced touch); `v3` is the improved map (committed with its norm), `v3s` adds synthetic touch patches. Improved actuator "D_tanh_tg3" = v3, block_rms, rbf_block, tanh, gain 3.

## 3. Learning-rule parameters
`policy_winner` argmin/anchored/forced; `policy_update` adam/ema (`policy_ema_eta` 0.05); `map_winner` argmin/anchored; `map_update` adam/ema (`map_ema_eta` 0.05).
- Anchored winner = `argmin_k ||x - w_k||^2 / (A_k / max A)`, A = Gaussian goal representation (`representation_sigma` 2). With strong noise it equals forced; with weak noise argmin. Correction to the formalisation: the literal eq. 5 pushes the winner away from the anchor (median 10.1 vs 5.1 grid units); the penalty form is the intended one.
- EMA: weights move by `eta S_j/(1+S_j)` toward the phi-weighted mean of executed policies. Adam rescales every step to about the learning rate, cancelling the local learning-rate modulation (mean abs change 0.100 for modulation scales 0.1, 1, 10).
- Executed policy = prototype + noise SD `0.01 + 20 x local incompetence`, times `policy_params_amplitude` 8.

## 4. Actuator experiments (3 seeds, 150 ep, epochs 100-150)
Success / alignment / touch / MI ctx-touch: baseline 0.809 / 0.156 / 0.067 / 0.169; v3 linear 0.448 / 0.117; v3 WTA 0.701 / 0.146; v3 RBF 0.732 / 0.170; RBF + tanh + gain 3 (D_tanh_tg3) 0.775 / 0.182 / 0.073 / 0.231. Encoding matters more than the map; none exceeds baseline success.
Diagnostics: rescaling weights by 1..0.01 cuts clipped fraction 0.99 -> 0.27 with success 0.74-0.81 (sign pattern, not magnitude); removing touch changes success <= 0.05 (open-loop reachable); policy controls (intact/shuffled/random/constant): baseline 0.81/0.77/0.74/0.64, D_tanh_tg3 0.79/0.78/0.84/0.65; 77-99% of weight energy lies outside the hidden-activity subspace; policy map learns slowly because nearest prototype is the source node 63/19/7% at noise 2/5/11 and 51% of (epoch, node) cells have exactly one event.

## 5. Learning-rule experiments (3 seeds, 150 ep; control D_tanh_tg3: success 0.775, alignment 0.186, winner=goal 21%)
Forced winner with Adam: no change. EMA argmin 0.725 / 0.214 / 32%; EMA anchored 0.775 / 0.250 / 43%; subspace policy 0.735 / 0.161; EMA anchored at amplitude 1-4 and lower noise: winner=goal 67-90% but weak actions and lower success (0.44-0.64); `policy_ema_eta` 0.2 (S4): alignment 0.300. Averaged update is the main ingredient; success follows vigour of movement.
Long run (6 seeds, 500 ep, epochs 400-500) control / U1 (EMA anchored) / S4: success 0.775 / 0.826 / 0.637; alignment 0.456 / 0.493 / 0.473; touch 0.135 / 0.163 / 0.128. U1 chosen for the sweeps.

## 6. Figs 5-7 sweeps (10 seeds, 1500 ep, epochs 1000-1500, former from epoch-1000 parasite weights)
| | alignment | success | MI ctx-policy | MI ctx-touch |
|---|---|---|---|---|
| improved agent | 0.592 | 0.794 | 0.793 | 0.181 |
| improved parasite | 0.589 | 0.259 | 0.969 | 0.031 |
| improved former | 0.601 | 0.719 | 0.859 | 0.126 |
| all-maps agent | 0.640 | 0.784 | 0.944 | 0.160 |
| all-maps parasite | 0.644 | 0.342 | | |
| all-maps former | 0.623 | 0.510 +- 0.361 | | |
| same-eq 0.05 agent / former | 0.342 / 0.408 | 0.770 / 0.314 | 0.712 | 0.133 |
| same-eq 0.2 agent / former | 0.457 / 0.494 | 0.740 / 0.451 | 0.881 | 0.135 |
Formers with success < 0.3: 0 / 4 / 6 / 3 (improved / all-maps / same-eq 0.05 / 0.2), not following alignment. All-maps alignment advantage +0.03-0.05 (7/10 seeds to epoch 1000, 5/10 later). Parasite alignment equals the agent's in all four while its success stays 0.23-0.34.
Map displacement of recovering formers (epochs 51/1500): touch 1.10/1.19, proprio 0.62/0.56, visual 0.21/0.30, policy 0.08/0.50; stuck seeds: policy 0.01 -> 0.22.
Topographic Gating link (`knowledgebase/topographic_gating.pdf`): the anchored E-step is the idealised case of its leakage bound but partly imposes alignment (goal acts as label); the averaged M-step is a damped move to the closed-form minimiser (descent holds for fixed winners); all-maps/same-eq sweeps are a first multimodal shared-anchor test (one agent, one task).

## 7. Demonstrations
Good segment: touch and proprio start away from the goal node, gain >= 1.5 grid units, end <= 3.5 and <= 0.6 of start distance; about 2-4% of segments qualify (196 improved, 257 all-maps over 10 seeds). Best seeds: 9 (improved, 32 good), 6 (all-maps, 37). Figure 4 (best posture per node): 15-34 of 100 nodes filled. Scripts `best_goal_trajectories.py`, `policy_demos.py`, `green_demos.py`, `fig4_seed.py`, `plot_postures.py`.

## 8. Limitations and open questions
3-seed probes (SD 0.1-0.25), 6-seed long runs; success also measures vigour; ad hoc good-trajectory thresholds; stuck-seed mechanism inferred from correlation; same-eq confounded with step size; no sweep with the original actuator. Open: reset competence on loading (or noise floor) and rerun stuck seeds; rate-matched same-eq comparison; reinitialise only touch/proprio maps of the former; low-dimensional posture-target policy ("hint 5"); structured prior for the policy map; rebuild Figs 5-7 with the original actuator.

## 9. Reproduction and data
```
python src/launch_fig567.py --root experiments/fig567_improved --seeds 0-9 --epochs 1500 --pretrain-epoch 1000 --epochs-to-test 50 \
  -o "grip_map_name='data/StoredGripActuatorMap_v3'" -o "grip_norm_name='data/StoredGripActuatorNorm_v3'" \
  -o "grip_input_norm='block_rms'" -o "grip_encoding='rbf_block'" -o "grip_out_fn='tanh'" -o grip_touch_gain=3.0 \
  -o "policy_winner='anchored'" -o "policy_update='ema'"
```
All-maps: add `-o "map_winner='anchored'"`; same-eq: also `-o "map_update='ema'" -o map_ema_eta=0.05` (or `policy_ema_eta=0.2 map_ema_eta=0.2`); `--stages parasite|former`. Tools: `launch_conditions.py`, `launch_sweep.py`, `plot_actuator_pilots.py`, `merge_runs_db.py`, diagnostics `diagnose_input_layer.py`, `saturation_touch.py`, `policy_controls.py`, `policy_topology.py`, `policy_subspace.py`. Conditions `pilot/conditions*.json`. Archives under `/workspace/home/kss_archive/`. Commits: c490bf3, 07a3968, 7af1a42, eaf703d, e2d7c38, 02f5084, 9c81f9b, 52f096f, 9c06cc0, 7d29807, cd57867, 0cb9808, f1e0c56, 05270d2, ecd0c74.

## 10. Figures (`figures_09/`)
`improved_fig5-7.png`, `allmaps_fig5-7.png`, `sameeq005_fig5-7.png`, `sameeq02_fig5-7.png`, `fig4_goalgrid_seed9_improved_sweep.png`.
