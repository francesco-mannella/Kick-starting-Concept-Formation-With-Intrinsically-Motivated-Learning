from argparse import Namespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import affordance_page as ap
import behaviour_affordance as ba

A = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb/analysis"
d = ap.load("aff", Namespace(root=str(A / "aff_records"), out=str(A), last=150), 107)
x = ba.behaviour_features(d["joints"])
k, _ = ba.choose_k(x)
labels = ba.kmeans(x, k).labels_
size = np.asarray(d["ctx"]) - 1
rot = np.unique(np.round(d["rot0"], 2), return_inverse=True)[1]
joints, per_cell = d["joints"], len(labels) // 9
points = ap.chain(d["full"])
low, high = points.reshape(-1, 9, 2).min((0, 1)) - 1, points.reshape(-1, 9, 2).max((0, 1)) + 1
order = np.argsort(-np.bincount(labels, minlength=k))
print("k", k, "episodes", np.bincount(labels)[order])
assert k == 4

fig, axes = plt.subplots(3, 4, figsize=(7, 6.3), height_ratios=(1.1, 1.3, 1), sharey="row", layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.03)
t = np.arange(joints.shape[1]) + ap.FIRST
for col, c in enumerate(order):
    m = labels == c
    top, middle, bottom = axes[:, col]
    for j in range(joints.shape[2]):
        top.plot(t, joints[m, :, j].mean(0), label=f"joint {j + 1}", lw=1.5)
    top.set_ylim(-2.3, 2.3)
    top.set_xticks([60, 100, 140])
    top.set_title(f"type {col + 1}\n{m.sum()} episodes", fontsize=11.5)
    ap.trajectory(middle, points[m].mean(0), False)
    middle.set_xlim(low[0], high[0])
    middle.set_ylim(low[1], high[1])
    middle.xaxis.set_major_locator(MaxNLocator(2, integer=True))
    middle.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    comp = np.array([[np.sum(m & (size == s) & (rot == r)) for r in range(3)] for s in range(3)])
    print(comp.tolist())
    bottom.imshow(comp, vmin=0, vmax=per_cell, cmap="Blues", aspect="auto")
    for s in range(3):
        for r in range(3):
            bottom.text(r, s, comp[s, r], ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if comp[s, r] > per_cell / 2 else "black")
    bottom.set_xticks(range(3), ["0", "22.5", "45"])
    bottom.set_yticks(range(3), ["small", "medium", "large"])
    for ax in (top, middle, bottom):
        ax.tick_params(labelsize=9.5, labelleft=col == 0)
    bottom.tick_params(axis="x", labelsize=9.5)
axes[0, 0].set_ylabel("joint angle (rad)", fontsize=10)
fig.supxlabel("rotation (deg)", fontsize=10)
joint_handles = axes[0, 0].get_legend_handles_labels()
tip_handles = axes[1, 0].get_legend_handles_labels()
fig.legend(joint_handles[0] + tip_handles[0], joint_handles[1] + tip_handles[1], loc="outside upper center", ncol=4,
           fontsize=11, frameon=False, handlelength=1.6, columnspacing=1.2, handletextpad=0.5)
for ext in ("png", "pdf"):
    fig.savefig(Path.home() / f"tmp/kss/ln/grounding/fig6_mid.{ext}", dpi=600)
