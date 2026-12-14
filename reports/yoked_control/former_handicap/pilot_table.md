| arm | success | contact | events | movement | median epochs to success .8 (seeds reaching it) |
|---|---|---|---|---|---|
| agent | 0.751 | 0.356 | 0.736 | 11.9 | 200 (4/5) |
| ctrl | 0.451 | 0.131 | 0.403 | 13.3 | 250 (2/5) |
| pol | 0.74 | 0.37 | 0.687 | 7.06 | 250 (5/5) |
| comp | 0.751 | 0.319 | 0.698 | 13.7 | 300 (5/5) |
| polcomp | 0.791 | 0.386 | 0.768 | 10.5 | 150 (5/5) |
| sens | 0.507 | 0.175 | 0.483 | 13 | 250 (4/5) |

Fraction of the agent-former gap closed, (arm - ctrl) / (agent - ctrl); in brackets the seeds with arm > ctrl and the paired Wilcoxon p against ctrl. Movement size is left out: the agent moves less than ctrl.

| arm | success | contact | events |
|---|---|---|---|
| pol | 0.96 (4/5, p 0.19) | 1.06 (5/5, p 0.062) | 0.85 (4/5, p 0.12) |
| comp | 1.00 (4/5, p 0.12) | 0.84 (5/5, p 0.062) | 0.89 (4/5, p 0.12) |
| polcomp | 1.13 (4/5, p 0.12) | 1.14 (5/5, p 0.062) | 1.09 (4/5, p 0.12) |
| sens | 0.19 (3/5, p 0.38) | 0.20 (4/5, p 0.12) | 0.24 (3/5, p 0.25) |

Per seed, success averaged over epochs 0-450:

seed|agent|comp|ctrl|pol|polcomp|sens
100|0.63|0.61|0.0|0.72|0.71|0.0
101|0.66|0.86|0.72|0.78|0.81|0.83
102|0.78|0.78|0.38|0.72|0.78|0.57
103|0.82|0.83|0.86|0.72|0.78|0.82
104|0.87|0.68|0.3|0.76|0.88|0.31

Largest difference between ctrl and the sweep's former over epochs 0-450: 0
