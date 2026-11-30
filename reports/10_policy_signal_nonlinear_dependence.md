# Where the policy signal lives: noise, effective output and a nonlinear dependence of the match on the policy (condensed)

2026-10-28, branch `speed_cheap_wins` (38da716 touch gate, 0de5469 and 210f0c7 posture/low-dim eta2, 2444566 default-off probes). Continues report 09 items 1-2. Full original in `~/tmp/kss/backup_notes/memory_reports_2026-11-30.tgz`.

## 1. Summary
1. Executed policies are almost entirely noise around their goal-node prototype (`noise_share` 0.88-1.0); context explains little of their weight-space variance (eta2 0.07 control, 0.10 gate); swapping policies between episodes costs nothing.
2. In weight space the deviation from the prototype does not predict the segment's match: ridge CV R2 <= 0, random forest on the top 10 prototype components <= 6%.
3. About 40% of the 75 hidden units are active, but the touch block carries 86% of the output energy and its pattern is almost constant: behaviour is a 5-d offset plus a small state-dependent part.
4. In the 5-d effective output the match depends on the policy nonlinearly: linear R2 -0.06..-0.01, random forest 0.02-0.19, above a shuffled null in all six runs.
5. So policy learning writes noisy full-vector samples into prototypes: about 370 of 375 weight directions do not reach the output. Event thresholds remove updates without adding signal; a match-weighted update confined to the effective output space fits the data.

## 2. Definitions
- `eta2` of context: share of executed-policy variance explained by context (episode-level permutation null, `policy_stats.py`); top-3/10 = after projecting on prototype PCs; posture eta2 uses the episode-mean joint posture.
- `noise_share` (`policy_stats.py:200`) = 1 - R2 of "policy = prototype of its goal node"; includes interpolation and prototype mismatch, can reach or exceed 1 when prototypes are small.
- Segment = one executed policy (75 x 5 values) with its steps; its match = maximum global match reached. Output = `tanh(hidden(state) . params)`, hidden = RBF in 3 blocks of 25 (touch, joints, eye), block gains 18/10.8/10.6.
- Data: champion + `touch_gate`, agent mode, 1000 epochs, seeds 0-2: `gate_long` (gate, control), `select_probe`, `strict_probe`; 382-632 segments per run (epochs 700-999).

## 3. Background (epochs 800-999, 3 seeds)
| | weight eta2 | top-3 | posture | adj MI | noise share | success | swap | constant |
|---|---|---|---|---|---|---|---|---|
| control | 0.072 | 0.33 | 0.25 | 0.51 | 0.89 | 0.77 | 0.79 | 0.56 |
| gate | 0.099 | 0.51 | 0.31 | 0.59 | 0.88 | 0.89 | 0.88 | 0.77 |
| selection 0.6 | 0.010 | 0.16 | 0.06 | 0.22 | 1.00 | 0.78 | 0.66 | 0.66 |
Gate: steadier success, no content dependence. Selection 0.6 starves the map (prototype norm 34 -> 8). Stricter success rules (match_incr_th 0.1; touch rise 0.1): success 0.58 / 0.69, no specificity gain. Prototype drift (path/net, epochs 500-999) 2.6-3.4, random walk 3.2; selection did not reduce it.

## 4. Weight-space check
Deviation = executed minus prototype (375 values); target = segment match; ridge and RF (150 trees) with 5-fold CV grouped by episode, shuffled-target null. Ridge CV R2: goal-node identity -0.11..0.06; deviation top 3 -0.03..0.02, top 10 -0.08..-0.03, all 375 -0.06..0.05 (null p95 about 0). RF top 10: 0.042, -0.002, 0.057 vs null -0.07. Same for touch and proprio parts separately.

## 5. Where the signal is
Hidden units (participation ratio of 25 per block): touch 13.6 per step (86% of output energy), joints 5.1 (10%), eye 4%. Effective output = mean hidden activation x deviation (5-d). RF R2 by run (gate 0/1/2, control 0/1/2): 0.06, 0.19, 0.02, 0.16, 0.05, 0.04, null max -0.02..-0.08; ridge -0.06..-0.01. The dependence is real, nonlinear, 2-3x stronger than in weight space. Candidate form: sign pattern (orthant) of the five outputs (report 09: success follows the sign pattern); a later orthant check found signs alone do not explain it (see memory `closed-probes`: dependence is in magnitudes).

## 6. Consequences
1. Thresholding events only removes updates; each remaining update still carries about 370 irrelevant noise dimensions.
2. `noise_share` about 0.9 reflects deviations in directions that never reach the output.
3. Candidates (default off, goal node kept as anchor): (a) project updates onto the span of visited hidden activations; (b) weight events by match relative to a per-node baseline. Excluded: hindsight anchoring (conflicts with topological alignment), posture-target policy (removes sensory feedback). Both candidates were later tested (outspace, reach probes): negative or partial.

## 7. Limitations and reproduction
3 seeds, one scalar target, forest null from 6-8 shuffles, effective output at the segment's mean state (eye at mean), correlational. Scripts (not in repo) `~/tmp/kss/signal_analysis/` (`signal_check.py`, `signal_rf.py`, `sparsity.py`, `signal_out.py`, `fixation.py`); run from `src/` with `PYTHONPATH=. MPLBACKEND=agg OMP_NUM_THREADS=1`; table `~/tmp/kss/signal_check_gate_control.csv`; stats via `policy_stats.py --counterfactual --dims 3,10`.
