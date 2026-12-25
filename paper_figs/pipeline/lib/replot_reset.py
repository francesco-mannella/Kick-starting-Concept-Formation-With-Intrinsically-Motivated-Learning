import sys
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import json
from config import LAST, OUT
src, out = sys.argv[1], sys.argv[2]
reached = json.loads((OUT / "fig9/fig9_data.json").read_text())["former parasite"]["reached"]
# a former that never reaches the criterion counts as later than any epoch
former_median = float(np.median([np.inf if e is None else e for e in reached.values()]))
curves = pd.read_csv(f"{src}/reset_gfb_curves.csv")
seeds = pd.read_csv(f"{src}/reset_gfb_per_seed.csv")
arms = [("agent", "agent", "#123f7a", "-"),
        ("comp", "reset predictor", "#f0921e", (0, (4, 1.6))),
        ("polcomp", "reset predictor + policy map", "black", (0, (6, 1.5, 1, 1.5))),
        ("pol", "reset policy map", "#8a5cc2", (0, (9, 2.5))),
        ("former", "former, no reset", "#35c48e", (0, (1, 1))),
        ("sens", "reset sensory maps", "#8c8c8c", (0, (5, 1.5, 1, 1.5, 1, 1.5)))]
MARKERS = {"agent": "o", "comp": "s", "polcomp": "D", "pol": "v", "former": "^", "sens": "X"}
plt.rcParams.update({"font.size": 22, "xtick.labelsize": 21, "ytick.labelsize": 21,
                     "axes.edgecolor": "#cccccc", "xtick.color": "#444444", "ytick.color": "#444444"})
fig, axs = plt.subplots(1, 3, figsize=(15, 7.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for ax, key, title, ylim in [(axs[0], "eval_episode_success_rate", "Success rate", (0, 1)),
                             (axs[1], "eval_early_contact", "Fraction of steps\nin contact", (0, 0.5))]:
    for arm, label, c, ls in arms:
        d = curves[(curves.key == key) & (curves.arm == arm)].sort_values("epoch")
        ax.plot(d.epoch, d["mean"], ls=ls, color=c, lw=3.5 if arm in ("agent", "former") else 2.5,
                marker=MARKERS[arm], ms=9, mec="white", mew=0.8, markevery=(list(MARKERS).index(arm) % 3, 3),
                label=label)
    ax.set_xlim(0, 500); ax.set_ylim(*ylim); ax.set_xticks([0, 250, 500])
    ax.set_xlabel("Epoch"); ax.set_title(title, loc="left")
    ax.grid(axis="y", color="#e6e6e6")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
ax = axs[2]
never = 760
rng = np.random.default_rng(0)
for i, (arm, label, c, ls) in enumerate([next(a for a in arms if a[0] == n) for n in ['agent', 'polcomp', 'comp', 'pol', 'former', 'sens']]):
    e = seeds[seeds.arm == arm].epochs_to_08.to_numpy()
    x = np.where(np.isnan(e), never, e)
    ax.scatter(x + rng.uniform(-8, 8, len(x)), i + rng.uniform(-0.22, 0.22, len(x)), s=90, color=c, marker=MARKERS[arm], zorder=3)
    # a study longer than the reset runs has the median of the former over all its epochs
    longer = arm == "former" and LAST > 500
    m = min(former_median, never) if longer else np.median(x)
    ax.plot([m] * 2, [i - 0.35, i + 0.35], color="black", lw=3.5, ls=(0, (2, 1)) if longer else "-", zorder=4)
ax.set_yticks(range(len(arms)))
ax.set_yticklabels(["agent", "predictor +\npolicy map", "predictor", "policy map", "former", "sensory maps"])
ax.axvline(670, color="#e6e6e6", lw=2)
ax.set_xticks([0, 250, 500, never]); ax.set_xticklabels(["0", "250", "500", "not\nreached"])
ax.set_xlim(-20, 820); ax.set_xlabel("Epoch")
ax.set_title("Epochs to reach\nsuccess 0.8", loc="left")
ax.grid(axis="y", color="#e6e6e6")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=20, handlelength=3.5)
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(out, dpi=600)
fig.savefig(out.replace(".png", ".svg"))
