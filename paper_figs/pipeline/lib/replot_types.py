import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
joints, arm, tips, comp = data["joints"], data["arm"], data["tips"], data["comp"]
low, high = data["low"], data["high"]
per_cell = comp.sum() // 9
t = np.arange(joints.shape[1]) + 50
JOINTS = [("#08306b", "-", "o"), ("#ff9d2e", "-", "s"), ("#1f8f3a", (0, (4, 1.5)), "^"),
          ("#d62728", (0, (1, 1)), "D"), ("#b497d6", "-", "v")]

n = len(comp)
NCOL = 4
nrow = -(-n // NCOL)
fig = plt.figure(figsize=(9.5, 6.3 * nrow), layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.03)
blocks = [sub.subplots(3, NCOL, height_ratios=(1.1, 1.3, 1), sharey="row") for sub in np.atleast_1d(fig.subfigures(nrow, 1, hspace=0.04))]
axes = np.concatenate(blocks, axis=1)
for col in range(n):
    top, middle, bottom = axes[:, col]
    for j in range(joints.shape[2]):
        color, dash, marker = JOINTS[j]
        top.plot(t, joints[col, :, j], color=color, ls=dash, lw=1.5, marker=marker, markevery=(4 + 5 * j, 28),
                 ms=4.5, mec="white", mew=0.4, label=f"joint {j + 1}")
    top.set_ylim(-2.3, 2.3)
    top.set_xticks([60, 100, 140])
    top.set_title(f"type {col + 1}\n{comp[col].sum()} episodes", fontsize=11.5)
    for step, color in ((0, "0.75"), (1, "0.25")):
        pts = arm[col, step]
        for line in (np.vstack([pts[:3], pts[[3, 6]].mean(0)]), pts[[3, 6]], pts[3:6], pts[6:9]):
            middle.plot(*line.T, color=color, lw=0.8, zorder=1)
    for i, style, color, name in ((0, "--", "#eb6834", "left tip"), (1, "-", "#123f7a", "right tip")):
        path = tips[col, :, i]
        middle.plot(*path.T, style, color=color, lw=2, label=name)
        middle.plot(*path[0], "s", mfc="white", color=color, ms=5)
        middle.plot(*path[-1], "o", color=color, ms=4.5)
    middle.set_aspect("equal")
    middle.set_xlim(low[0], high[0])
    middle.set_ylim(low[1], high[1])
    middle.xaxis.set_major_locator(MaxNLocator(2, integer=True))
    middle.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    bottom.imshow(comp[col], vmin=0, vmax=per_cell, cmap="Blues", aspect="auto")
    for s in range(3):
        for r in range(3):
            bottom.text(r, s, comp[col, s, r], ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if comp[col, s, r] > per_cell / 2 else "black")
    bottom.set_xticks(range(3), ["0", "22.5", "45"])
    bottom.set_yticks(range(3), ["small", "medium", "large"])
    for ax in (top, middle, bottom):
        ax.tick_params(labelsize=9.5, labelleft=col % NCOL == 0)
    bottom.tick_params(axis="x", labelsize=9.5)
for block in blocks:
    block[0, 0].set_ylabel("joint angle (rad)", fontsize=10)
fig.supxlabel("rotation (deg)", fontsize=10)
handles, names = [sum(pair, []) for pair in zip(axes[0, 0].get_legend_handles_labels(), axes[1, 0].get_legend_handles_labels())]
fig.legend(handles, names, loc="outside upper center", ncol=7, fontsize=10, frameon=False, handlelength=2.2, columnspacing=1.0, handletextpad=0.4)
for ext in ("png", "svg"):
    fig.savefig(out / f"fig_movement_types.{ext}", dpi=600)
