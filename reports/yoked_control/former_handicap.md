# Why the former yoked agent learns worse than the agent (2026-12-14)

## Summary

- The handicap is carried by the inherited **policy prototypes** and **competence predictor**. Resetting either one to a fresh initialisation closes about all of the success gap (bil4c, seeds 100-104, epochs 0-450). Resetting both does too.
- Resetting the visual, touch and proprioception maps closes about a fifth of it.
- The inherited prototypes are not collapsed. They are as spread out as the agent's, but their movements rarely make contact (fraction of steps in contact .03-.08, agent .41), while the inherited predictor rates them almost as competent as the agent's (.75-.79, agent .81-.84).
- Why either reset is enough is not established. Low noise relative to the prototype size fits, but the competence curves do not fully support it (section 6).
- The causal test was run on one sweep with 5 replications.

## 1. The question

In the yoked-control sweeps the agent learns from scratch and the former starts from the yoked agent's controller at epoch 1499. The former learns more slowly. Ten replications, epochs 0-500. Epochs to success use Fig 9's 3-evaluation smoothing, censored at epoch 500 to match the pilot:

| sweep | success, agent / former | fraction of steps in contact | median epochs to success .8 (replications reaching it) |
|---|---|---|---|
| gfb `knorm2sigma3inv001gfb` | .83 / .66 | .41 / .24 | 150 (10/10) / 300 (9/10) |
| bil4 `...gfbbil4` | .85 / .53 | .39 / .19 | 175 (10/10) / 350 (8/10) |
| bil4c `...gfbbil4c` | .79 / .38 | .37 / .12 | 200 (9/10) / 350 (4/10) |

The medians cover only the replications that reach .8, so read them with the counts. Fig 9 itself counts crossings up to epoch 1500, so its former medians are higher: 300 (10/10), 400 (9/10) and 525 (8/10) for gfb, bil4 and bil4c; the agent's are unchanged.

## 2. What the former inherits

`launch_fig567.py` loads `weights-parasite.npy` (the yoked agent at epoch 1499) with `SMMain --load_weights`. `SMController.load` sets:

| key | content | effect at the start of the former |
|---|---|---|
| `policy` | policy map prototypes (375 parameters x 100 nodes) | the movements tried |
| `predict` | competence of each node | exploration noise, learning rate, weighting of the visual goal candidates |
| `visual`, `ssensory`, `proprio` | sensory maps | goals, match and events |

Noise sigma = base + (max - base) x (1 - global competence) x (1 - local competence). The competence grid is recomputed from the inherited predictor, so it is in effect from the start. The match baseline and the random generator state are not carried over.

## 3. Hypotheses

| | hypothesis | prediction |
|---|---|---|
| H1 | the yoked policy map collapsed | prototypes less spread and of lower rank |
| H2 | false competence | higher competence and lower noise than its behaviour justifies |
| H3 | the bilateral gain distorts the sensory maps | yoked maps further from the agent's in bil4c than in gfb |
| H4 | stricter event threshold for the former | a consequence of small or useless movements, checked as a mediator |

Earlier checks had ruled out fewer events, goals or touch onsets at epoch 1499, and an inherited touch map unlike the agent's (best-match cosine .95).

## 4. Weight diagnostic

`former_diag.py`, three sweeps x seeds 100-109, three weight sets: Y (yoked 1499), A (agent 1499), F (fresh, same seed, before any update). Movement, contact and events are measured on 360 perturbed episodes without exploration noise and without learning. Noise sigma and global competence are reconstructed from the weights (mean over the 100 nodes) and were not checked against a logged value of the former.

![diagnostic](former_handicap/diag_bars.png)

The plan's decision rule (Y differs from F in 8 of 10 seeds) does not discriminate: F is untrained, so every trained map passes it. The comparisons below are Y against A.

| measure | gfb Y / A | bil4 Y / A | bil4c Y / A |
|---|---|---|---|
| policy prototype spread | 278 / 252 | 310 / 319 | 297 / 285 |
| policy effective rank | 2.7 / 2.6 | 3.3 / 2.9 | 3.7 / 4.0 |
| movement size | 8.1 / 12.0 | 10.5 / 14.2 | 9.7 / 13.0 |
| fraction of steps in contact | .081 / .429 | .046 / .407 | .034 / .412 |
| fraction of episodes with an event | .12 / .90 | .09 / .94 | .08 / .85 |
| global competence | .75 / .84 | .75 / .81 | .79 / .84 |
| noise sigma | 3.2 / 1.8 | 3.2 / 2.3 | 2.6 / 1.8 |
| touch prototypes, best-match cosine to A | .945 | .927 | .911 |
| visual prototypes, best-match cosine to A | .953 | .960 | .952 |

**H1: the yoked policy map collapsed.** The yoked map learns its own movements at times set by the agent's events, so averaging should pull the prototypes together. Prediction: prototypes less spread and of lower rank than the agent's.

Result: not supported. Spread and rank of Y match A. What differs is contact, lower in Y in 10/10 seeds in every sweep.

**H2: false competence.** The predictor is trained on events the yoked agent did not cause, so the former starts out rating itself competent where it is not. Prediction: higher competence and lower noise than its behaviour justifies.

Result: supported as a mismatch between competence and behaviour. In bil4c Y rates itself .79 (A .84) while .08 of its episodes have an event (A .85). Its noise is higher than the agent's at 1499 but far below the 20 of a fresh start. Across seeds, lower noise goes with a later success .8 (Spearman -.48, -.69, -.20).

**H3: the bilateral gain distorts the sensory maps.** The gain also multiplies the learning rate of the touch and proprioception maps, changing match and goals. Prediction: yoked maps further from the agent's in bil4c than in gfb.

Result: the predicted direction holds for touch, weakly. The best-match cosine falls from .945 to .911 (lower in bil4c than in gfb in 10/10 seeds). The reset of the sensory maps (section 5) shows this is not the main cause. A node-by-node cosine (.26-.35, in `diag.csv`) is much lower because the two maps place similar prototypes on different nodes.

**H4: a stricter event threshold for the former.** The former's events come at a lower match, where the 0.01/m rule asks for a larger rise, so more of them are lost early. This would be a consequence of its movements, not an independent cause. Prediction: lower match at events than the agent's.

Result: Y's match at events in former epochs 0-100 is lower than the agent's (.42-.44 against .48-.51), as predicted. Whether this slows learning was not tested.

- Contact of the inherited prototypes is the measure that follows the former's speed most consistently: Spearman with epochs to .8 is -.67, -.68, -.75. For movement size it is -.81, -.91, -.30.

In `diag.csv`, `epochs_to_08` is the first raw crossing with never reached set to 1500. It serves only for these correlations and differs from the table of section 1.

## 5. Reset pilot

bil4c, former from the yoked 1499 weights with the listed keys replaced by those of F. 500 epochs (the plan said 300, too short for the former to reach success .8), seeds 100-104. ctrl, pol and comp ran on mind2, polcomp and sens on mind1.

Check of the procedure: ctrl equals the sweep's former in every compared value over epochs 0-450. A replay of seed 100 gave bit-identical weights and metrics on both machines.

![pilot](former_handicap/pilot_timecourse.png)

Means over epochs 0-450:

| arm | reset to fresh | success | fraction of steps in contact | fraction of episodes with an event | movement size | median epochs to success .8 (replications reaching it) |
|---|---|---|---|---|---|---|
| agent | (the sweep's agent) | .751 | .356 | .736 | 11.9 | 200 (4/5) |
| ctrl | nothing | .451 | .131 | .403 | 13.3 | 250 (2/5) |
| pol | policy | .740 | .370 | .687 | 7.1 | 250 (5/5) |
| comp | predictor | .751 | .319 | .698 | 13.7 | 300 (5/5) |
| polcomp | policy, predictor | .791 | .386 | .768 | 10.5 | 150 (5/5) |
| sens | sensory maps | .507 | .175 | .483 | 13.0 | 250 (4/5) |

Fraction of the agent-former gap closed, (arm - ctrl) / (agent - ctrl):

| arm | success | contact | events | replications with success above ctrl |
|---|---|---|---|---|
| pol | 0.96 | 1.06 | 0.85 | 4/5 |
| comp | 1.00 | 0.84 | 0.89 | 4/5 |
| polcomp | 1.13 | 1.14 | 1.09 | 4/5 |
| sens | 0.19 | 0.20 | 0.24 | 3/5 |

Success averaged over epochs 0-450, per seed:

| seed | agent | ctrl | pol | comp | polcomp | sens |
|---|---|---|---|---|---|---|
| 100 | .63 | .00 | .72 | .61 | .71 | .00 |
| 101 | .66 | .72 | .78 | .86 | .81 | .83 |
| 102 | .78 | .38 | .72 | .78 | .78 | .57 |
| 103 | .82 | .86 | .72 | .83 | .78 | .82 |
| 104 | .87 | .30 | .76 | .68 | .88 | .31 |

- The gap comes from seeds 100, 102 and 104. In 101 and 103 ctrl already matches or exceeds the agent.
- With 5 replications a two-sided Wilcoxon test cannot go below p = .0625, so the counts are the evidence.
- Movement size does not mediate the effect: pol moves least and still closes the gap.
- The comp reset changes three things together: noise, learning rate, and the choice of goals (with zero competence the goal is the uniform average of the visual candidates).

## 6. Conclusion

**What is established.** In bil4c the former is held back by the combination it inherits: prototypes that rarely make contact, together with a predictor that rates them as competent. Removing either one is enough. The sensory maps play a minor part.

**Candidate mechanism, not established.** Exploration noise relative to the prototype size (noise sigma x sqrt(375) / prototype norm) at the start:

| start | ratio |
|---|---|
| yoked weights (ctrl) | .096 |
| agent at 1499 | .070 |
| comp (yoked prototypes, zero competence) | .73 |
| pol (fresh prototypes, yoked competence) | 20 |
| polcomp (fresh) | 154 |

Both resets raise the ratio by a factor of 8 or more, so both free the search from the inherited prototypes. The competence curves do not show a sustained difference in noise, though: in ctrl the competence of the selected goals falls within 50 epochs. Mean local competence of the selected goals (`eval_mean_comp`; not the global competence of section 4):

| epoch | agent | ctrl | pol | comp | polcomp | sens |
|---|---|---|---|---|---|---|
| 0 | .00 | .69 | .68 | .01 | .01 | .65 |
| 50 | .32 | .45 | .38 | .24 | .41 | .48 |
| 100 | .53 | .42 | .42 | .43 | .61 | .51 |
| 200 | .65 | .44 | .68 | .60 | .64 | .52 |
| 450 | .79 | .56 | .79 | .71 | .67 | .59 |

If the mechanism holds, it acts in the first 50 epochs, which this pilot samples only once.

**The bilateral gain.** The contact of the inherited prototypes falls from gfb to bil4 to bil4c (.081, .046, .034), and the former's success falls with it (.66, .53, .38). The inherited competence is higher and the noise lower in bil4c than in gfb (8/10 seeds each), with bil4 close to gfb. This is a correlation across three sweeps; the resets were run on bil4c only.

## 7. Implications and next tests

- The former's deficit comes from what the yoked controller learned about acting (prototypes and their predicted competence), not from its sensory maps. In bil4c this makes the former learn more slowly over the first 500 epochs than a fresh agent, mostly through 3 of 5 seeds. It says nothing about the end of training: at epoch 1499 the gfb former scores higher than the agent on success above a null policy (.39 against .31).
- For the yoked-control argument: the lack of a benefit from yoked pretraining is not evidence that passively received sensory experience is useless. polcomp keeps only the yoked sensory maps and learns about as fast as the agent. The measured cost comes from the inherited policy and predictor, both trained on events the yoked agent did not cause.
- polcomp, which keeps only the yoked sensory maps, is slightly above the agent (.79 against .75). With 5 replications this is not evidence of a benefit from them.

Next tests:
1. pol and comp on seeds 105-109 and on gfb, to get 10 replications and to test the gain dependence causally.
2. Evaluation every 10 epochs over epochs 0-100 for ctrl, pol and comp.
3. Separate the parts of comp: keep the inherited goal weighting and reset only what sets noise and learning rate.
4. Scale the inherited prototypes down without changing the predictor, to test the noise ratio.

## 8. Commands, code and data

Code: `code_yoked` at 997ba91 on both machines (same training code as the sweep's 8392764). New scripts: `src/former_reset.py`, `src/former_diag.py`, `src/former_pilot.py` (canonical copies in `src/` on grasp3t; the ones run are in the pilot folder).

```
K=~/tmp/kss/ln; B=$K/pilot_former    # PYTHONPATH=$K/code_yoked/src:$K/code_yoked/tools/box2dsim:$B
python $B/former_reset.py --sweep $K/yoked/knorm2sigma3inv001gfbbil4c --out $B
bash $B/pilot.sh 5 100-104 500 ctrl pol comp    # mind2; polcomp sens on mind1
python $B/former_diag.py --root $K/yoked --out $K/former_diag --parallel 10
python $B/former_pilot.py --sweep $K/yoked/knorm2sigma3inv001gfbbil4c --pilot $B --diag $K/former_diag/diag.csv --out $B/readout
```

`pilot.sh` runs `launch_fig567.py --stages former --epochs 500 --pretrain-epoch 1499` with the bil4c options, then `gain_offline.py --every 50 --early 500 --stages former`.

Data: `mind2:~/tmp/kss/ln/pilot_former/` (one root per arm), `mind2:~/tmp/kss/ln/former_diag/`. Tables: `reports/yoked_control/former_handicap/{diag.csv,summary.txt,pilot.csv,pilot_table.md}`.
