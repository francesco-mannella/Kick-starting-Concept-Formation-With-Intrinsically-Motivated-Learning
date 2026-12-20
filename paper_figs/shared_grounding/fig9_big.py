import sqlite3
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from plot_early_learning import PANELS, SERIES, epochs_to
from plot_fig567 import COLORS, GRID, INK, INK2, style, wide_table

con = sqlite3.connect(f"file:{Path.home()}/tmp/kss/ln/yoked/knorm2sigma3inv001gfb/runs.db?mode=ro", uri=True)
reached = {label: epochs_to(wide_table(con, group, "eval_episode_success_rate"), 0.8) for label, group in SERIES}
TITLE, LABEL, TICK, LEGEND = 19.5, 17.5, 16.5, 18.5
TITLES = ["Success rate", "Fraction of steps\nin contact", "Epochs to reach\nsuccess 0.8"]

fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), facecolor="white", layout="constrained")
fig.get_layout_engine().set(wspace=0.06)
for ax, title, (_, key, ylim) in zip(axes, TITLES, PANELS):
    for label, group in SERIES:
        w = wide_table(con, group, key).loc[:500]
        for seed in w:
            ax.plot(w.index, w[seed], color=COLORS[label], linewidth=1.0, alpha=0.35, linestyle="--" if reached[label].get(seed) is None else "-")
        ax.plot(w.index, w.mean(axis=1), color=COLORS[label], linewidth=3, label=label, marker="o", markersize=6)
    ax.set_xlim(0, 500)
    ax.xaxis.set_major_locator(MultipleLocator(250))
    ax.set_ylim(*ylim) if ylim else ax.set_ylim(bottom=0)

ax = axes[2]
never_x = max(e for r in reached.values() for e in r.values() if e is not None) + 150
rng = np.random.default_rng(0)
for i, (label, _) in enumerate(SERIES):
    values = list(reached[label].values())
    x = np.array([never_x if v is None else v for v in values], float)
    ax.scatter(x, i + rng.uniform(-0.15, 0.15, len(x)), color=COLORS[label], s=70, zorder=3)
    ax.plot([np.median([v for v in values if v is not None])] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=2.5)
    print(label, sorted(values, key=lambda v: 1e9 if v is None else v))

for ax, title in zip(axes, TITLES):
    style(ax)
    ax.set_facecolor("white")
    ax.set_title(title, color=INK, fontsize=TITLE, loc="left")
    ax.set_xlabel("Epoch", color=INK2, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
ax = axes[2]
ax.set_yticks(range(len(SERIES)), ["agent", "former\nparasite"], color=INK2)
ax.set_ylim(-0.6, len(SERIES) - 0.4)
ax.axvline(never_x - 75, color=GRID, linewidth=1.5)
ax.set_xticks([0, 250, 500, never_x], ["0", "250", "500", "never"])
ax.set_xlim(-25, never_x + 90)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, labelcolor=INK, fontsize=LEGEND)
for ext in ("png", "pdf"):
    fig.savefig(Path.home() / f"tmp/kss/ln/grounding/fig9_big.{ext}", dpi=600, facecolor="white")
