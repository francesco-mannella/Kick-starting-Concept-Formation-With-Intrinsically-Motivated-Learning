# Sigma 5 compared with the paper (10 seeds)

Neighbourhood width of the map updates, `internal_sigma`: 5 (sweep `mainsigma5`) against 3 (sweep `paper20`). 1500 epochs in each stage. Written 2026-12-25. Data: `sigma5_vs_paper.csv`.

## Result

- Final success does not change. At epoch 1499 the agent succeeds in .97 of the test episodes (paper .96), its yoked agent in .06 (.07) and the former in .84 (.86).
- The agent's policies become interchangeable. With the policies shuffled among the used nodes the agent still succeeds in .73 of the episodes (paper .58), in all 10 seeds, so success above the null policy falls from .29 to .15.
- Two measures of flexible control fall by a third to a half: events lost with another movement from .33 to .23 (9 of 10 seeds), object copies handled flexibly from .35 to .17 (8 of 10 seeds).
- The policies in use are more alike. The distance between them falls from 251 to 136 and their correlation rises from .83 to .95, in all 10 seeds, and already at epoch 250.
- Learning is slower at the start for alignment (.69 against .72 at epoch 200, 9 of 10 seeds). The median number of epochs to success .8 is the same (agent 150, former 600).
- No clear difference in the information measures I(C;E) and I(G;E), in contact, or in any measure of the former during its own training. The former starts with a slightly higher alignment (.84 against .81), inherited from the yoked agent.

## Do never-chosen goals learn more?

- Your question was whether all prototypes, also the never-chosen ones, gain information about successful policies. The imposed-goal test measures it: a goal that the agent never chooses in free runs is imposed, and we record whether its event is reached.
- With its own policy, a never-chosen goal succeeds equally often with both widths: .66 with sigma 3 and .67 with sigma 5 (4 seeds up, 6 down, p 1.0). So never-chosen policies did not become better for their own goals; they already worked in the paper's runs.
- With the policy of another goal, the event of a never-chosen goal is reached more often: .48 with sigma 3, .59 with sigma 5 (8 up, 2 down, p .02). For chosen goals the rise is larger: .57 to .73 (10 up, p .002).
- The higher success under the null policy therefore comes from policies that resemble each other and serve many goals, not from better policies on unused nodes. The null policy itself shuffles only used nodes, so it says nothing about never-chosen ones.
- A likely mechanism is that the wide early neighbourhood pulls much of the policy map towards the same movement. This was not tested: it would need, for example, a run with the wide neighbourhood on the sensory maps only.

## Limits

- 10 replications for sigma 5 (seeds 100-109, sweep mainsigma5), compared seed by seed with the same seeds of the paper's sweep (paper20). The two sweeps differ only in internal_sigma (3 or 5).
- 172 comparisons without correction. 27 have p below .05, where chance alone would give about 9. With 10 pairs the smallest possible p is .002, so no single row survives a correction for the number of tests. The rows for shuffled policies, events lost, flexible copies and policy distance agree with each other, which counts for more than any single p.
- The absence of a difference in a row does not show that the two widths are equal: with 10 seeds only large differences are visible.
- The sigma-5 version of the paper will use 20 seeds (these 10 and 10 new ones); its numbers will replace these.

## Variables

- **agent, yoked, former**: The agent that chooses its goals; the agent that learns from the agent's episodes without choosing; the same yoked agent when it later chooses its own goals. For the former, epochs count from the start of its own training.
- **paper20, paper10, sigma 5**: Means over the 20 seeds of the paper, over its seeds 100-109, and over seeds 100-109 with sigma 5. SD: standard deviation over seeds.
- **up, down, p**: Seeds where sigma 5 is higher or lower than the paper's run of the same seed; the rest are ties. p: Wilcoxon signed-rank test on the pairs.
- **success rate**: Fraction of the 18 test episodes of a checkpoint in which the match event of the pursued goal occurs.
- **success, own policy; success, shuffled policy; success above null policy**: Success on 360 perturbed episodes with the learned policies; the same with the policies of the used nodes shuffled among those nodes (mean of 3 shuffles); the difference between the two.
- **alignment**: Mean over the 100 nodes of the alignment held by the predictor, tanh(6 x smoothed value), as in the Methods. 0 is none, 1 is full.
- **epochs to success .8**: First test epoch at which success averaged over 3 tests reaches .8. The row gives means, with 1550 for a seed that never reaches it.
- **steps in contact**: Fraction of time steps in which the hand touches the object, mean of the tests at epochs 0-500.
- **episodes with an event**: Fraction of the 360 perturbed episodes with a match event.
- **events lost with another movement**: How many events disappear when the arm replays a movement of another type, compared with another episode of the same type, multiplied by the fraction of episodes with an event.
- **H(E), I(C;E), I(G;E)**: Entropy of the touch effect E; information that the seen object C (9 visual groups) and the chosen goal G (6 policy groups) give about it. In bits, without subtraction of the chance level, as quoted in the paper.
- **imposed goals**: Each of the 100 goals is imposed on 90 object copies. 'Chosen on that object', 'only on other objects' and 'never chosen' refer to the free runs. 'Run with another goal's policy' scores the event of a goal on runs made with the policies of the other goals.
- **object copies handled flexibly**: Fraction of object copies on which at least two goals in use lead to different movements and different effects, each reaching its own goal. 'Mismatched goals': the same after goals and runs are paired at random.
- **policy map**: Distances are Euclidean, between the 375 policy weights of two nodes. Used: chosen at least once in the free runs.

## Full table

### Agent

| measure | epoch | paper20 (SD) | paper10 | sigma 5 (SD) | up | down | p |
|---|---|---|---|---|---|---|---|
| success rate | 50 | 0.83 (0.15) | 0.83 | 0.72 (0.20) | 3 | 6 | 0.238 |
| success rate | 200 | 0.96 (0.10) | 0.98 | 0.92 (0.07) | 1 | 5 | 0.062 |
| success rate | 500 | 0.97 (0.08) | 0.97 | 0.99 (0.04) | 1 | 1 | 1.000 |
| success rate | 1499 | 0.96 (0.08) | 0.96 | 0.97 (0.05) | 2 | 2 | 1.000 |
| success above null policy | 250 | 0.32 (0.15) | 0.32 | 0.16 (0.10) | 1 | 9 | 0.014 |
| success above null policy | 500 | 0.32 (0.11) | 0.33 | 0.17 (0.11) | 1 | 9 | 0.004 |
| success above null policy | 1499 | 0.27 (0.09) | 0.29 | 0.15 (0.08) | 0 | 10 | 0.002 |
| success, own policy | 1499 | 0.87 (0.06) | 0.87 | 0.89 (0.07) | 5 | 4 | 0.570 |
| success, shuffled policy | 250 | 0.55 (0.16) | 0.54 | 0.71 (0.11) | 8 | 2 | 0.027 |
| success, shuffled policy | 500 | 0.57 (0.12) | 0.56 | 0.70 (0.10) | 8 | 2 | 0.014 |
| success, shuffled policy | 1499 | 0.60 (0.10) | 0.58 | 0.73 (0.09) | 10 | 0 | 0.002 |
| alignment | 200 | 0.73 (0.05) | 0.72 | 0.69 (0.04) | 1 | 9 | 0.010 |
| alignment | 500 | 0.80 (0.04) | 0.79 | 0.79 (0.03) | 4 | 6 | 0.625 |
| alignment | 1499 | 0.84 (0.02) | 0.84 | 0.85 (0.01) | 6 | 4 | 0.625 |
| epochs to success .8 (never = 1550; means) |  | 138 (122) | 105 | 130 (75.3) | 3 | 0 | 0.250 |
| fraction of steps in contact, epochs 0-500 |  | 0.40 (0.05) | 0.42 | 0.41 (0.05) | 6 | 4 | 1.000 |
| episodes with an event | 250 | 0.87 (0.08) | 0.87 | 0.86 (0.08) | 4 | 6 | 1.000 |
| events lost with another movement | 250 | 0.34 (0.11) | 0.33 | 0.27 (0.07) | 4 | 6 | 0.193 |
| episodes with an event | 500 | 0.89 (0.06) | 0.89 | 0.87 (0.06) | 4 | 6 | 0.492 |
| events lost with another movement | 500 | 0.35 (0.11) | 0.35 | 0.26 (0.09) | 2 | 8 | 0.037 |
| episodes with an event | 1499 | 0.87 (0.06) | 0.87 | 0.89 (0.07) | 6 | 4 | 0.557 |
| events lost with another movement | 1499 | 0.32 (0.07) | 0.33 | 0.23 (0.08) | 1 | 9 | 0.010 |
| H(E), bits | 50 | 1.28 (0.18) | 1.28 | 1.17 (0.19) | 3 | 7 | 0.275 |
| I(C;E), bits | 50 | 0.62 (0.11) | 0.61 | 0.55 (0.16) | 4 | 6 | 0.492 |
| I(G;E), bits | 50 | 0.46 (0.15) | 0.41 | 0.47 (0.14) | 5 | 5 | 0.322 |
| H(E), bits | 500 | 1.27 (0.22) | 1.28 | 1.37 (0.17) | 5 | 5 | 0.322 |
| I(C;E), bits | 500 | 0.54 (0.18) | 0.52 | 0.57 (0.21) | 4 | 6 | 1.000 |
| I(G;E), bits | 500 | 0.48 (0.21) | 0.46 | 0.45 (0.23) | 4 | 6 | 1.000 |
| H(E), bits | 1499 | 1.26 (0.26) | 1.24 | 1.40 (0.21) | 7 | 3 | 0.035 |
| I(C;E), bits | 1499 | 0.50 (0.20) | 0.51 | 0.54 (0.20) | 4 | 6 | 0.846 |
| I(G;E), bits | 1499 | 0.42 (0.18) | 0.43 | 0.41 (0.21) | 5 | 5 | 0.846 |
| imposed goals: success, goals chosen on that object | 50 | 0.77 (0.11) | 0.79 | 0.71 (0.12) | 2 | 8 | 0.152 |
| imposed goals: success, other goals chosen on that object | 50 | 0.70 (0.10) | 0.71 | 0.71 (0.08) | 4 | 6 | 0.922 |
| imposed goals: success, goals chosen only on other objects | 50 | 0.56 (0.12) | 0.57 | 0.57 (0.09) | 4 | 6 | 0.922 |
| imposed goals: success, goals never chosen | 50 | 0.57 (0.10) | 0.56 | 0.52 (0.08) | 2 | 8 | 0.375 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 50 | 0.39 (0.08) | 0.38 | 0.38 (0.07) | 6 | 4 | 1.000 |
| imposed goals: event of the chosen goal, run with another goal's policy | 50 | 0.47 (0.13) | 0.46 | 0.49 (0.11) | 6 | 4 | 0.769 |
| goals chosen in free runs | 50 | 28.3 (3.71) | 28.1 | 26.4 (2.37) | 3 | 7 | 0.102 |
| object copies handled flexibly | 50 | 0.26 (0.12) | 0.29 | 0.26 (0.15) | 4 | 6 | 0.750 |
| object copies handled flexibly, mismatched goals | 50 | 0.15 (0.09) | 0.15 | 0.14 (0.07) | 4 | 6 | 0.769 |
| imposed goals: success, goals chosen on that object | 500 | 0.89 (0.07) | 0.89 | 0.87 (0.09) | 4 | 5 | 0.441 |
| imposed goals: success, other goals chosen on that object | 500 | 0.80 (0.10) | 0.81 | 0.80 (0.08) | 4 | 6 | 0.695 |
| imposed goals: success, goals chosen only on other objects | 500 | 0.67 (0.10) | 0.67 | 0.62 (0.09) | 4 | 6 | 0.432 |
| imposed goals: success, goals never chosen | 500 | 0.65 (0.12) | 0.64 | 0.64 (0.07) | 4 | 6 | 0.922 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 500 | 0.48 (0.11) | 0.46 | 0.56 (0.05) | 8 | 2 | 0.037 |
| imposed goals: event of the chosen goal, run with another goal's policy | 500 | 0.58 (0.11) | 0.57 | 0.72 (0.09) | 9 | 1 | 0.004 |
| goals chosen in free runs | 500 | 29.4 (4.74) | 28.7 | 27.2 (3.43) | 3 | 7 | 0.180 |
| object copies handled flexibly | 500 | 0.34 (0.18) | 0.34 | 0.19 (0.16) | 1 | 9 | 0.021 |
| object copies handled flexibly, mismatched goals | 500 | 0.21 (0.12) | 0.20 | 0.12 (0.10) | 1 | 9 | 0.049 |
| imposed goals: success, goals chosen on that object | 1499 | 0.87 (0.08) | 0.86 | 0.89 (0.07) | 5 | 5 | 0.846 |
| imposed goals: success, other goals chosen on that object | 1499 | 0.80 (0.10) | 0.80 | 0.81 (0.09) | 5 | 5 | 0.846 |
| imposed goals: success, goals chosen only on other objects | 1499 | 0.67 (0.11) | 0.67 | 0.64 (0.10) | 4 | 6 | 0.557 |
| imposed goals: success, goals never chosen | 1499 | 0.66 (0.11) | 0.66 | 0.67 (0.06) | 4 | 6 | 1.000 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 1499 | 0.49 (0.11) | 0.48 | 0.59 (0.04) | 8 | 2 | 0.019 |
| imposed goals: event of the chosen goal, run with another goal's policy | 1499 | 0.58 (0.11) | 0.57 | 0.73 (0.09) | 10 | 0 | 0.002 |
| goals chosen in free runs | 1499 | 29.1 (5.01) | 28.1 | 27.8 (3.74) | 5 | 4 | 0.977 |
| object copies handled flexibly | 1499 | 0.33 (0.17) | 0.35 | 0.17 (0.14) | 2 | 8 | 0.010 |
| object copies handled flexibly, mismatched goals | 1499 | 0.20 (0.13) | 0.20 | 0.13 (0.09) | 5 | 5 | 0.322 |
| policy map: nodes used | 250 | 29.0 (3.80) | 29.0 | 24.5 (2.95) | 1 | 9 | 0.041 |
| policy map: nodes used | 1499 | 28.1 (5.26) | 28.1 | 27.8 (3.74) | 5 | 4 | 0.977 |
| policy map: distance between used policies | 250 | 253 (18.0) | 253 | 139 (14.3) | 0 | 10 | 0.002 |
| policy map: distance between used policies | 1499 | 251 (15.8) | 251 | 136 (15.0) | 0 | 10 | 0.002 |
| policy map: correlation between used policies | 250 | 0.83 (0.03) | 0.83 | 0.95 (0.02) | 10 | 0 | 0.002 |
| policy map: correlation between used policies | 1499 | 0.83 (0.03) | 0.83 | 0.95 (0.01) | 10 | 0 | 0.002 |
| policy map: distance of unused policies to nearest used | 250 | 76.0 (17.6) | 76.0 | 42.1 (5.49) | 0 | 10 | 0.002 |
| policy map: distance of unused policies to nearest used | 1499 | 81.7 (16.2) | 81.7 | 42.1 (6.40) | 0 | 10 | 0.002 |

### Yoked agent

| measure | epoch | paper20 (SD) | paper10 | sigma 5 (SD) | up | down | p |
|---|---|---|---|---|---|---|---|
| success rate | 50 | 0.08 (0.14) | 0.07 | 0.01 (0.04) | 1 | 4 | 0.312 |
| success rate | 200 | 0.09 (0.16) | 0.08 | 0.08 (0.18) | 2 | 2 | 1.000 |
| success rate | 500 | 0.04 (0.11) | 0.03 | 0.07 (0.14) | 3 | 1 | 0.625 |
| success rate | 1499 | 0.10 (0.16) | 0.07 | 0.06 (0.09) | 3 | 3 | 0.906 |
| success above null policy | 250 | -0.03 (0.09) | -0.04 | 0.03 (0.09) | 6 | 2 | 0.055 |
| success above null policy | 500 | -0.04 (0.09) | -0.03 | 0.00 (0.01) | 4 | 4 | 0.461 |
| success above null policy | 1499 | -0.01 (0.03) | -0.01 | 0.00 (0.02) | 5 | 4 | 0.250 |
| success, own policy | 1499 | 0.08 (0.13) | 0.07 | 0.04 (0.08) | 3 | 4 | 0.469 |
| success, shuffled policy | 250 | 0.10 (0.12) | 0.09 | 0.04 (0.07) | 3 | 5 | 0.461 |
| success, shuffled policy | 500 | 0.09 (0.12) | 0.08 | 0.04 (0.08) | 3 | 5 | 0.461 |
| success, shuffled policy | 1499 | 0.09 (0.14) | 0.08 | 0.04 (0.06) | 4 | 5 | 0.496 |
| alignment | 200 | 0.67 (0.04) | 0.67 | 0.68 (0.05) | 5 | 5 | 0.625 |
| alignment | 500 | 0.76 (0.03) | 0.77 | 0.79 (0.03) | 6 | 4 | 0.322 |
| alignment | 1499 | 0.81 (0.02) | 0.81 | 0.85 (0.01) | 9 | 1 | 0.010 |
| episodes with an event | 250 | 0.08 (0.12) | 0.05 | 0.07 (0.15) | 3 | 5 | 1.000 |
| events lost with another movement | 250 | 0.03 (0.05) | 0.02 | 0.03 (0.08) | 3 | 4 | 0.938 |
| episodes with an event | 500 | 0.05 (0.09) | 0.04 | 0.04 (0.09) | 3 | 5 | 0.844 |
| events lost with another movement | 500 | 0.02 (0.03) | 0.02 | 0.01 (0.03) | 1 | 5 | 0.219 |
| episodes with an event | 1499 | 0.08 (0.13) | 0.07 | 0.04 (0.08) | 3 | 4 | 0.469 |
| events lost with another movement | 1499 | 0.03 (0.05) | 0.03 | 0.01 (0.02) | 2 | 5 | 0.219 |
| H(E), bits | 50 | 0.64 (0.54) | 0.64 | 0.44 (0.57) | 4 | 4 | 0.641 |
| I(C;E), bits | 50 | 0.34 (0.31) | 0.34 | 0.16 (0.22) | 3 | 5 | 0.312 |
| I(G;E), bits | 50 | 0.24 (0.23) | 0.25 | 0.16 (0.21) | 4 | 4 | 0.547 |
| H(E), bits | 500 | 0.69 (0.54) | 0.63 | 0.48 (0.64) | 4 | 4 | 0.641 |
| I(C;E), bits | 500 | 0.33 (0.33) | 0.36 | 0.16 (0.22) | 2 | 6 | 0.383 |
| I(G;E), bits | 500 | 0.27 (0.27) | 0.29 | 0.16 (0.24) | 2 | 6 | 0.383 |
| H(E), bits | 1499 | 0.66 (0.60) | 0.57 | 0.51 (0.68) | 4 | 4 | 0.844 |
| I(C;E), bits | 1499 | 0.25 (0.31) | 0.27 | 0.16 (0.21) | 4 | 4 | 0.844 |
| I(G;E), bits | 1499 | 0.22 (0.27) | 0.26 | 0.14 (0.22) | 3 | 5 | 0.547 |
| imposed goals: success, goals chosen on that object | 50 | 0.07 (0.11) | 0.06 | 0.02 (0.03) | 2 | 6 | 0.195 |
| imposed goals: success, other goals chosen on that object | 50 | 0.06 (0.09) | 0.05 | 0.03 (0.04) | 2 | 6 | 0.195 |
| imposed goals: success, goals chosen only on other objects | 50 | 0.04 (0.06) | 0.03 | 0.03 (0.04) | 3 | 5 | 0.547 |
| imposed goals: success, goals never chosen | 50 | 0.04 (0.05) | 0.04 | 0.04 (0.05) | 4 | 5 | 0.820 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 50 | 0.04 (0.04) | 0.04 | 0.03 (0.03) | 5 | 5 | 0.922 |
| imposed goals: event of the chosen goal, run with another goal's policy | 50 | 0.06 (0.07) | 0.06 | 0.03 (0.04) | 3 | 6 | 0.359 |
| goals chosen in free runs | 50 | 29.9 (3.39) | 29.5 | 24.4 (4.20) | 1 | 7 | 0.023 |
| object copies handled flexibly | 50 | 0.01 (0.03) | 0.00 | 0.00 (0.01) | 0 | 1 | 1.000 |
| object copies handled flexibly, mismatched goals | 50 | 0.00 (0.01) | 0.00 | 0.00 (0.00) | 1 | 4 | 0.125 |
| imposed goals: success, goals chosen on that object | 500 | 0.05 (0.08) | 0.04 | 0.04 (0.09) | 3 | 5 | 0.773 |
| imposed goals: success, other goals chosen on that object | 500 | 0.06 (0.07) | 0.04 | 0.05 (0.06) | 3 | 5 | 1.000 |
| imposed goals: success, goals chosen only on other objects | 500 | 0.05 (0.07) | 0.04 | 0.04 (0.06) | 4 | 4 | 1.000 |
| imposed goals: success, goals never chosen | 500 | 0.06 (0.07) | 0.04 | 0.05 (0.07) | 3 | 5 | 0.945 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 500 | 0.07 (0.07) | 0.06 | 0.04 (0.06) | 4 | 5 | 0.734 |
| imposed goals: event of the chosen goal, run with another goal's policy | 500 | 0.08 (0.11) | 0.07 | 0.04 (0.07) | 3 | 5 | 0.547 |
| goals chosen in free runs | 500 | 29.1 (3.97) | 30.0 | 28.4 (3.78) | 3 | 6 | 0.406 |
| object copies handled flexibly | 500 | 0.00 (0.02) | 0.00 | 0.00 (0.00) | 0 | 0 | 1.000 |
| object copies handled flexibly, mismatched goals | 500 | 0.01 (0.03) | 0.01 | 0.00 (0.00) | 2 | 3 | 0.625 |
| imposed goals: success, goals chosen on that object | 1499 | 0.09 (0.14) | 0.07 | 0.04 (0.08) | 3 | 4 | 0.578 |
| imposed goals: success, other goals chosen on that object | 1499 | 0.09 (0.11) | 0.07 | 0.05 (0.08) | 2 | 6 | 0.383 |
| imposed goals: success, goals chosen only on other objects | 1499 | 0.06 (0.08) | 0.05 | 0.03 (0.07) | 3 | 5 | 0.742 |
| imposed goals: success, goals never chosen | 1499 | 0.06 (0.08) | 0.05 | 0.05 (0.07) | 5 | 4 | 1.000 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 1499 | 0.07 (0.08) | 0.06 | 0.05 (0.07) | 5 | 4 | 1.000 |
| imposed goals: event of the chosen goal, run with another goal's policy | 1499 | 0.11 (0.14) | 0.09 | 0.04 (0.06) | 3 | 5 | 0.250 |
| goals chosen in free runs | 1499 | 29.8 (3.93) | 29.7 | 29.1 (2.38) | 5 | 4 | 0.856 |
| object copies handled flexibly | 1499 | 0.01 (0.03) | 0.00 | 0.00 (0.01) | 1 | 2 | 1.000 |
| object copies handled flexibly, mismatched goals | 1499 | 0.01 (0.03) | 0.02 | 0.00 (0.00) | 2 | 3 | 0.312 |

### Former yoked agent

| measure | epoch | paper20 (SD) | paper10 | sigma 5 (SD) | up | down | p |
|---|---|---|---|---|---|---|---|
| success rate | 50 | 0.23 (0.24) | 0.21 | 0.10 (0.17) | 2 | 5 | 0.281 |
| success rate | 200 | 0.50 (0.34) | 0.51 | 0.23 (0.27) | 1 | 7 | 0.109 |
| success rate | 500 | 0.71 (0.33) | 0.67 | 0.58 (0.37) | 3 | 5 | 0.664 |
| success rate | 1499 | 0.84 (0.19) | 0.86 | 0.84 (0.33) | 5 | 3 | 0.977 |
| success above null policy | 250 | 0.24 (0.14) | 0.25 | 0.13 (0.11) | 3 | 7 | 0.160 |
| success above null policy | 500 | 0.28 (0.16) | 0.29 | 0.19 (0.16) | 2 | 8 | 0.275 |
| success above null policy | 1499 | 0.32 (0.15) | 0.34 | 0.30 (0.16) | 4 | 6 | 0.557 |
| success, own policy | 1499 | 0.74 (0.18) | 0.76 | 0.74 (0.27) | 5 | 4 | 1.000 |
| success, shuffled policy | 250 | 0.27 (0.18) | 0.22 | 0.13 (0.17) | 4 | 6 | 0.322 |
| success, shuffled policy | 500 | 0.32 (0.17) | 0.28 | 0.33 (0.26) | 5 | 5 | 0.625 |
| success, shuffled policy | 1499 | 0.42 (0.13) | 0.42 | 0.43 (0.20) | 6 | 4 | 0.846 |
| alignment | 0 | 0.80 (0.02) | 0.81 | 0.84 (0.01) | 9 | 1 | 0.010 |
| alignment | 200 | 0.61 (0.11) | 0.62 | 0.58 (0.04) | 4 | 6 | 0.322 |
| alignment | 500 | 0.70 (0.11) | 0.69 | 0.63 (0.12) | 3 | 7 | 0.275 |
| alignment | 1499 | 0.78 (0.08) | 0.79 | 0.78 (0.11) | 5 | 5 | 0.922 |
| epochs to success .8 (never = 1550; means) |  | 662 (488) | 770 | 755 (374) | 5 | 4 | 0.977 |
| fraction of steps in contact, epochs 0-500 |  | 0.16 (0.11) | 0.14 | 0.12 (0.11) | 4 | 6 | 0.769 |
| episodes with an event | 250 | 0.50 (0.28) | 0.47 | 0.27 (0.26) | 4 | 6 | 0.193 |
| events lost with another movement | 250 | 0.19 (0.11) | 0.18 | 0.11 (0.10) | 4 | 6 | 0.275 |
| episodes with an event | 500 | 0.61 (0.28) | 0.58 | 0.53 (0.36) | 5 | 5 | 0.846 |
| events lost with another movement | 500 | 0.26 (0.13) | 0.24 | 0.18 (0.14) | 3 | 7 | 0.275 |
| episodes with an event | 1499 | 0.75 (0.18) | 0.77 | 0.74 (0.27) | 6 | 4 | 1.000 |
| events lost with another movement | 1499 | 0.28 (0.09) | 0.31 | 0.25 (0.15) | 4 | 6 | 0.322 |
| imposed goals: success, goals chosen on that object | 50 | 0.17 (0.22) | 0.11 | 0.07 (0.11) | 4 | 4 | 1.000 |
| imposed goals: success, other goals chosen on that object | 50 | 0.15 (0.14) | 0.12 | 0.08 (0.14) | 3 | 5 | 0.547 |
| imposed goals: success, goals chosen only on other objects | 50 | 0.11 (0.13) | 0.09 | 0.06 (0.12) | 4 | 4 | 0.844 |
| imposed goals: success, goals never chosen | 50 | 0.09 (0.10) | 0.06 | 0.05 (0.08) | 5 | 4 | 1.000 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 50 | 0.08 (0.09) | 0.07 | 0.05 (0.08) | 5 | 4 | 0.910 |
| imposed goals: event of the chosen goal, run with another goal's policy | 50 | 0.11 (0.14) | 0.08 | 0.05 (0.08) | 3 | 5 | 0.641 |
| goals chosen in free runs | 50 | 30.9 (3.46) | 31.2 | 31.1 (3.54) | 5 | 4 | 0.930 |
| object copies handled flexibly | 50 | 0.02 (0.04) | 0.02 | 0.01 (0.01) | 1 | 4 | 0.375 |
| object copies handled flexibly, mismatched goals | 50 | 0.02 (0.04) | 0.02 | 0.00 (0.01) | 3 | 2 | 1.000 |
| imposed goals: success, goals chosen on that object | 500 | 0.60 (0.29) | 0.59 | 0.52 (0.37) | 5 | 5 | 0.846 |
| imposed goals: success, other goals chosen on that object | 500 | 0.45 (0.21) | 0.43 | 0.47 (0.29) | 6 | 4 | 0.695 |
| imposed goals: success, goals chosen only on other objects | 500 | 0.39 (0.19) | 0.37 | 0.36 (0.23) | 6 | 4 | 1.000 |
| imposed goals: success, goals never chosen | 500 | 0.38 (0.19) | 0.35 | 0.37 (0.24) | 4 | 6 | 1.000 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 500 | 0.23 (0.12) | 0.21 | 0.26 (0.18) | 4 | 6 | 0.769 |
| imposed goals: event of the chosen goal, run with another goal's policy | 500 | 0.31 (0.17) | 0.28 | 0.33 (0.26) | 4 | 6 | 0.769 |
| goals chosen in free runs | 500 | 30.6 (3.80) | 31.1 | 28.3 (3.40) | 2 | 8 | 0.156 |
| object copies handled flexibly | 500 | 0.16 (0.19) | 0.18 | 0.13 (0.14) | 5 | 5 | 0.574 |
| object copies handled flexibly, mismatched goals | 500 | 0.07 (0.09) | 0.08 | 0.07 (0.07) | 5 | 5 | 0.846 |
| imposed goals: success, goals chosen on that object | 1499 | 0.75 (0.18) | 0.78 | 0.73 (0.28) | 5 | 5 | 0.846 |
| imposed goals: success, other goals chosen on that object | 1499 | 0.59 (0.13) | 0.63 | 0.64 (0.24) | 7 | 3 | 0.492 |
| imposed goals: success, goals chosen only on other objects | 1499 | 0.49 (0.11) | 0.52 | 0.52 (0.20) | 7 | 3 | 0.625 |
| imposed goals: success, goals never chosen | 1499 | 0.48 (0.12) | 0.50 | 0.52 (0.20) | 5 | 5 | 0.769 |
| imposed goals: event of a never-chosen goal, run with another goal's policy | 1499 | 0.30 (0.10) | 0.32 | 0.37 (0.16) | 6 | 4 | 0.557 |
| imposed goals: event of the chosen goal, run with another goal's policy | 1499 | 0.40 (0.14) | 0.40 | 0.47 (0.19) | 6 | 4 | 0.193 |
| goals chosen in free runs | 1499 | 30.2 (3.12) | 30.7 | 29.9 (3.38) | 4 | 6 | 0.729 |
| object copies handled flexibly | 1499 | 0.18 (0.14) | 0.22 | 0.15 (0.12) | 3 | 6 | 0.098 |
| object copies handled flexibly, mismatched goals | 1499 | 0.09 (0.08) | 0.10 | 0.09 (0.07) | 2 | 8 | 0.322 |
