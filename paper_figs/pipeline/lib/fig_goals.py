import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt

from config import AN, LAST, map_side, upto

S = AN / "goals"
EP = upto(50, 100, 250, 500)
D = pd.concat([pd.read_csv(S / f"res/{e:06d}_{map_side() ** 2 // 10}_95.csv") for e in EP])
COL = dict(agent="#123f7a", parasite="#e0621f", former="#35c48e"); NAME = dict(agent="active agent", parasite="parasite", former="former parasite")
plt.rcParams.update({"font.size": 16})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.3, 1]))
rng = np.random.default_rng(0)
x, ticks = 0, []
for meas in ("success", "specific"):
    for kind in ("own", "other_used"):
        for g, dx in (("agent", -0.29), ("former", 0), ("parasite", 0.29)):
            d = D[(D.group == g) & (D.epoch == LAST)]
            v, b = d[f"{meas}_m_{kind}"].values, d[f"{meas}1_{kind}"].mean()
            q = ax.violinplot(v, [x + dx], widths=.27, showextrema=False)["bodies"][0]
            y = q.get_paths()[0].vertices; y[:, 1] = y[:, 1].clip(v.min(), v.max())
            q.set_facecolor(COL[g]); q.set_edgecolor(COL[g]); q.set_alpha(.3); q.set_linewidth(1.4)
            ax.scatter(x + dx + rng.uniform(-.045, .045, len(v)), v, s=26, color=COL[g], edgecolor="white", linewidth=.6, zorder=3, clip_on=False)
            ax.plot([x + dx - .11, x + dx + .11], [np.nanmean(v)] * 2, color="black", lw=3, zorder=4)
            ax.plot([x + dx - .13, x + dx + .13], [b] * 2, color="0.35", lw=2, ls=(0, (1.5, 1)), zorder=4)
        ticks.append(x); x += 1
    x += .35
ax.set_xticks(ticks, ["own\ngoal", "other\ngoals", "own\ngoal", "other\ngoals"]); ax.set_ylim(0, 1.28); ax.set_yticks(np.arange(0, 1.01, .2))
for c, t in ((np.mean(ticks[:2]), "success"), (np.mean(ticks[2:]), "specific success")): ax.text(c, 1.03, t, ha="center", fontsize=16)
ax.set_ylabel("fraction of episodes"); ax.set_title("a  Goals imposed on an object", loc="left", fontsize=20)
h = [plt.Line2D([], [], marker="o", ls="", color=COL[g], ms=7, label=NAME[g]) for g in ("agent", "former", "parasite")]
h += [plt.Line2D([], [], color="black", lw=3, label="mean"), plt.Line2D([], [], color="0.35", lw=2, ls=(0, (1.5, 1)), label="mismatched goals")]
ax.legend(handles=h, frameon=False, fontsize=13, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.02), columnspacing=1, handletextpad=.4, handlelength=1.4)
e = np.array([q for q in EP if q <= 500])
for g in ("agent", "former", "parasite"):
    d = D[(D.group == g) & (D.epoch <= 500)].groupby("epoch"); m, s = d.flex_copies_used.mean(), d.flex_copies_used.sem()
    bx.fill_between(e, m - s, m + s, color=COL[g], alpha=.18, lw=0); bx.plot(e, m, "-o", color=COL[g], lw=2.5, ms=8, label=NAME[g], clip_on=False, zorder=3)
    bx.plot(e, d.flex1_copies_used.mean(), ":", color=COL[g], lw=2)
bx.plot([], [], ":", color="0.35", lw=2, label="mismatched goals")
bx.set_xlim(0, 500); bx.set_xticks([50, 100, 250, 500]); bx.set_ylim(0, max(.5, 1.25 * bx.dataLim.y1)); bx.set_yticks(np.arange(0, .51, .1)); bx.set_xlabel("training epoch"); bx.set_ylabel("fraction of object copies")
bx.set_title("b  Copies handled flexibly", loc="left", fontsize=20); bx.legend(frameon=False, fontsize=13, ncol=2, loc="upper left")
for a in (ax, bx):
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(w_pad=2.5)
out = Path(sys.argv[1]); fig.savefig(out / "fig_goals_objects.pdf"); fig.savefig(out / "fig_goals_objects.svg"); fig.savefig(out / "fig_goals_objects.png", dpi=90)
