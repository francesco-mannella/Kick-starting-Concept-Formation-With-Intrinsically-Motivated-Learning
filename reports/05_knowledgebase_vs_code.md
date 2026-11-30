# Knowledgebase vs current code (condensed)

Sources in `knowledgebase/`: (1) `goal-formation.pdf` (draft, Zubek, Mannella, Tummolini; the paper the code should reproduce), (2) `topological_alignment_formalization.html` (STM energy, block coordinate descent, alignment, modulation eqs 14-16), (3) `topographic_gating.pdf` (deep-decoder STM for continual learning, 2026-09-24; imports maturity modulation and the shared anchor; states the cross-modal shared anchor "has never been tested beyond a single modality"), (4) `stm_full_linear_ring.html` (JS toy: two 8x8 maps, ring anchors, SGD M-step).
Draft in one line: goals are interactions; four topological maps (vision = condition, policy = action, touch + proprio = effects) share an anchor; intrinsic signal = match increase between touch/proprio winners and the goal point; learning rate, sigma and noise follow predicted competence; results: alignment improves control, a yoked parasite aligns without control, parasite pretraining does not speed learning.

## Matches
4 maps on 10x10 (`internal_size=100`); sizes 300/40/5/375; match on touch and proprio only (`modalities_weights=(0,1,1,0)`); success event = touch match rises and global match exceeds running max (`computeMatchSimple`, `mmask`); goal from visual representations weighted by predicted match (`choose_policy`); competence-scaled noise; KDE predictor (`SMPredictKDE`); parasite/former (`train_parasite`, `SMEnvParasite`); success = at least 2 policies; MI with KMeans k=10.

## Discrepancies (by impact; (verify) = not tested)
1. Match width: draft `exp(-|x-g|^2/25)`; code `exp(-d^2/match_sigma^2)` with 1.5 (0.8 in recent runs); formalisation uses `2 sigma^2`: three conventions.
2. Learning-rate modulation probably cancelled by Adam (verify): code multiplies loss by `goals*local_lr` then one Adam step. Confirmed later (report 09 sec 3): mean abs change 0.100 for modulation 0.1, 1, 10. So modulation acts through sigma and noise only.
3. Anchor: code uses fixed `representation_sigma` 2.0 as the extrinsic factor (Def. 2, not Def. 6); re-entrant mixing is dead code; toy anneals `sigma_t` 3.0 -> 0.8, code does not.
4. Inverse mapping: draft `W^T r(z)` blend; code `STM.backward` uses the single argmax prototype; Topographic Gating argues for smooth readout.
5. M-step: formalisation proves monotone descent for closed-form centroid/SGD; code takes one Adam step (momentum across epochs).
6. Competence: draft `C_tot = mean(c)`, gate `1 - tanh(3 C_tot)`; code `mean(tanh(decay c))` with decay 5, `local_incompetence = (1 - global)(1 - local)`; global LR modulation commented out.
7. Success/stopping: code adds `match_incr_th` (0.001, 0.01 recent), `cum_match_stop_th`, fixed epoch count (1000, 3000 recent); draft figures run to 1500, text says 1000.
8. Environment: draft text has three objects; code has 3 colours x 2 stretches x 3 rotations = 18 types.
9. Eq 10 (2023) averages all modalities; code uses touch and proprio only.
10. Code comment says noise-free evaluation is "much worse" though `zero_noise=True` is default; the draft never mentions it.
11. Zubek citation year: draft 2024, Topographic Gating 2025.
12. Predictor: draft `c += alpha psi`; code `c += lr (psi - c)` (better); repeated indices apply one increment per node per call (`np.add.at` if each episode should count).
13. "Internal alignment" in Figs 5-7 is not named in the code; closest is `grid_comp_mean`.
14. Untested: learning with new contexts mid-training (staged-context experiment would test it).

## Relation to Topographic Gating
The draft is where the shared-anchor claim is tested; cite consistently. Anchor placement: supervised per class (TG) vs derived from the current policy (draft). TG modulates only sigma_r; if item 2 holds, the draft effectively does too, so drop the learning-rate claim. The leakage bound could set `representation_sigma`, grid size and goal spacing (hand-set now). Readout: TG smooth, code argmax.

## Toy HTML as an oracle
Port to a ~60-line Python test: same data through the written formula and `stm.SMSTM` with Adam, compare C_tot curves (tests items 2, 3, 5 without the simulator).

## Suggested order
Decide the reference (draft or code) for items 1-7; run the Adam-vs-SGD toy and `local_lr` scaling checks; seeded smoke run + checksum before touching `SMMain.py`; then refactor/speed (archive in `00_archive_speed_and_plans.md`; speed items that change numerics wait for the reference); update the draft (environment text, match equation/width, predictor equation, citation year, evaluation-noise note, readout).
