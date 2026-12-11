import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

base = "/home/fmannella/tmp/kss/ln/affordance"
Path(base, "pagefigs").mkdir(exist_ok=True)
for n in ("min", "knorm"):
    for seed in range(100, 110):
        z = np.load(f"{base}/{n}/aff_{seed}.npz")
        k, lab, joints = int(z["k"]), z["labels"], z["joints"][:, int(z["onset"]) - 1:]
        size = np.asarray(z["ctx"]) - 1
        rot = np.unique(np.round(z["rot0"], 2), return_inverse=True)[1]
        order = np.argsort(-np.bincount(lab, minlength=k))
        rows = int(np.ceil(k / 4))
        fig = plt.figure(figsize=(11, 3.9 * rows + 0.4), layout="constrained")
        grid = fig.subfigures(rows, 4, squeeze=False)
        t = np.arange(joints.shape[1]) + int(z["onset"])
        lo, hi = joints.mean(0).min() - 0.6, joints.mean(0).max() + 0.6
        for col, c in enumerate(order):
            m = lab == c
            sub = grid[col // 4, col % 4]
            top, bottom = sub.subplots(2, 1, height_ratios=(1.1, 1))
            for j in range(joints.shape[2]):
                top.plot(t, joints[m, :, j].mean(0), label=f"joint {j + 1}")
            top.set_ylim(min(lo, -1.8), max(hi, 1.0))
            top.set_title(f"cluster {col + 1}: {m.sum()} episodes", fontsize=10)
            top.tick_params(labelsize=7)
            if col == 0:
                top.legend(fontsize=6, ncol=2)
                top.set_ylabel("joint angle (rad)", fontsize=8)
            comp = np.array([[np.sum(m & (size == s) & (rot == r)) for r in range(3)] for s in range(3)])
            bottom.imshow(comp, vmin=0, vmax=40, cmap="Blues", aspect="auto")
            for s in range(3):
                for r in range(3):
                    bottom.text(r, s, comp[s, r], ha="center", va="center", fontsize=8, color="white" if comp[s, r] > 20 else "black")
            bottom.set_xticks(range(3), ["0", "22.5", "45"])
            bottom.set_yticks(range(3), ["small", "medium", "large"])
            bottom.tick_params(labelsize=7)
            bottom.set_xlabel("rotation (deg)", fontsize=8)
        fig.savefig(f"{base}/pagefigs/{n}_{seed}.png", dpi=100)
        plt.close(fig)
