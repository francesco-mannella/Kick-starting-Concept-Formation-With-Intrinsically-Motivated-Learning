import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

base = sys.argv[1]
res = {n: json.load(open(f"{base}/{n}/summary.json")) for n in ("min", "knorm")}
keys = [k for k, v in res["min"]["100"].items() if not isinstance(v, list)]
print(f"{'measure':<22}{'MIN':>16}{'knorm2sigma3':>16}{'p':>8}  knorm>MIN")
for key in keys:
    a, b = (np.array([res[n][s][key] for s in sorted(res[n])]) for n in ("min", "knorm"))
    p = wilcoxon(b - a).pvalue if np.any(a != b) else 1.0
    cells = "".join(f"{v.mean():9.3f} +-{v.std(ddof=1) / np.sqrt(len(v)):.3f}" for v in (a, b))
    print(f"{key:<22}{cells}{p:8.3f}  {int(np.sum(b > a))}/10")
for n in res:
    print(n, "k per seed", [res[n][s]["k"] for s in sorted(res[n])])
    for name in ("allk_stability", "allk_before", "allk_touch", "allk_cell"):
        print(n, f"{name:<15}", " ".join(f"{v:.2f}" for v in np.mean([res[n][s][name] for s in res[n]], 0)))
    for name in ("touch_cost", "match_cost"):
        v = np.array([res[n][s][name] for s in sorted(res[n])])
        print(n, name, "p vs 0", round(float(wilcoxon(v).pvalue), 4), f"{int((v > 0).sum())}/10 positive")

for n, label in (("min", "MIN"), ("knorm", "knorm2sigma3")):
    z = np.load(f"{base}/{n}/aff_100.npz")
    k, lab, joints = int(z["k"]), z["labels"], z["joints"][:, int(z["onset"]) - 1:]
    size = np.asarray(z["ctx"]) - 1
    rot = np.unique(np.round(z["rot0"], 2), return_inverse=True)[1]
    order = np.argsort(-np.bincount(lab, minlength=k))
    fig, ax = plt.subplots(2, k, figsize=(2.6 * k, 5), squeeze=False, sharey="row")
    t = np.arange(joints.shape[1]) + int(z["onset"])
    for col, c in enumerate(order):
        m = lab == c
        for j in range(joints.shape[2]):
            ax[0, col].plot(t, joints[m, :, j].mean(0), label=f"joint {j + 1}")
        ax[0, col].set_title(f"cluster {col + 1}: {m.sum()} episodes", fontsize=9)
        comp = np.array([[np.sum(m & (size == s) & (rot == r)) for r in range(3)] for s in range(3)])
        ax[1, col].imshow(comp, vmin=0, vmax=40, cmap="Blues")
        for s in range(3):
            for r in range(3):
                ax[1, col].text(r, s, comp[s, r], ha="center", va="center", fontsize=8, color="white" if comp[s, r] > 20 else "black")
        ax[1, col].set_xticks(range(3), ["0", "22.5", "45"])
        ax[1, col].set_yticks(range(3), ["small", "medium", "large"])
        ax[1, col].set_xlabel("rotation (deg)", fontsize=8)
    ax[0, 0].set_ylabel("joint angle (rad)")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"{label}, seed 100: behaviour clusters (mean joint trajectory; episodes per size x rotation)")
    fig.tight_layout()
    fig.savefig(f"{base}/clusters_{n}.png", dpi=110)
