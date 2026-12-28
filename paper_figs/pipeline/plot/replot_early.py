import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

SERIES = [("agent", "parasite"), ("former parasite", "former")]
PANELS = [("Success rate", "eval_episode_success_rate", (0, 1)), ("Fraction of steps in contact", "eval_early_contact", None)]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
COLORS = {"agent": "#123f7a", "former parasite": "#35c48e"}
STYLES = {"agent": ("-", "o"), "former parasite": ((0, (1, 1)), "^")}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)

data = json.loads(Path(sys.argv[1]).read_text())
reached = {label: data[label]["reached"] for label, _ in SERIES}
TITLE, LABEL, TICK, LEGEND = 19.5, 17.5, 16.5, 18.5
TITLES = ["a  Success rate", "b  Fraction of steps\nin contact", "c  Epochs to reach\nsuccess 0.8"]

fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), facecolor="white", layout="constrained")
fig.get_layout_engine().set(wspace=0.06)
for ax, title, (_, key, ylim) in zip(axes, TITLES, PANELS):
    for label, group in SERIES:
        d = data[label][key]
        w = pd.DataFrame({"m": d["mean"]}, index=d["epoch"])
        m, sd = w["m"], pd.Series(d["sd"], index=d["epoch"])
        ax.fill_between(w.index, m - sd, m + sd, color=COLORS[label], alpha=0.2, linewidth=0)
        ax.plot(w.index, m, color=COLORS[label], linewidth=3, label=label, linestyle=STYLES[label][0], marker=STYLES[label][1], markersize=8,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    ax.set_xlim(0, 500)
    ax.xaxis.set_major_locator(MultipleLocator(250))
    ax.set_ylim(*ylim) if ylim else ax.set_ylim(bottom=0)

ax = axes[2]
never_x = max(e for r in reached.values() for e in r.values() if e is not None) + 150
short = never_x <= 650
if short:
    never_x = 760
rng = np.random.default_rng(0)
for i, (label, _) in enumerate(SERIES):
    values = list(reached[label].values())
    x = np.array([never_x if v is None else v for v in values], float)
    ax.scatter(x, i + rng.uniform(-0.15, 0.15, len(x)), color=COLORS[label], marker=STYLES[label][1], s=90, zorder=3)
    # a replication that never reaches the threshold counts as later than any epoch
    med = np.median([np.inf if v is None else v for v in values])
    med = min(med, never_x)
    ax.plot([med] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=2.5)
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
ax.axvline(never_x - (130 if short else 75), color=GRID, linewidth=1.5)
ax.set_xticks([0, 250, 500, never_x], ["0", "250", "500", "not\nreached" if short else "never"])
ax.set_xlim(-25, never_x + 90)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, labelcolor=INK, fontsize=LEGEND, handlelength=3.5)
if all(v is not None for r in reached.values() for v in r.values()):
    ax = axes[2]
    ax.lines[-1].remove()
    ax.set_xticks([0, 500, 1000], ['0', '500', '1000'])
    ax.set_xlim(-25, 1220)
for ext in ("png", "svg"):
    fig.savefig(Path(sys.argv[2]) / f"fig9_early_learning.{ext}", dpi=600, facecolor="white")
