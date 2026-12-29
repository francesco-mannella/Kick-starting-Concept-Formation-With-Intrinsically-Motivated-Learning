import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt

from config import AN

S = AN / "goals"
EP = [50, 100, 250, 500, 1499]
D = pd.concat([pd.read_csv(S / f"res/{e:06d}_10_95.csv") for e in EP]).merge(pd.read_csv(S / "res/goals_per_object.csv"), on=["epoch", "group", "seed"], validate="1:1")
COL = dict(agent="#123f7a", parasite="#e0621f", former="#35c48e"); NAME = dict(agent="active agent", parasite="parasite", former="former parasite")
plt.rcParams.update({"font.size": 16})
out = Path(sys.argv[1])


def lines(ax, col, null, ep):
    for g in ("agent", "former", "parasite"):
        d = D[(D.group == g) & D.epoch.isin(ep)].groupby("epoch"); m, s = d[col].mean(), d[col].sem()
        ax.fill_between(ep, m - s, m + s, color=COL[g], alpha=.18, lw=0); ax.plot(ep, m, "-o", color=COL[g], lw=2.5, ms=8, label=NAME[g], clip_on=False, zorder=3)
        ax.plot(ep, d[null].mean(), ":", color=COL[g], lw=2)
    ax.plot([], [], ":", color="0.35", lw=2, label="mismatched goals")
    ax.set_xlabel("training epoch")


def save(fig, name):
    for a in fig.axes:
        for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    for e in ("pdf", "svg"): fig.savefig(out / f"{name}.{e}")
    fig.savefig(out / f"{name}.png", dpi=90)


def violins(ax, cols, rng):
    for x, (col, null) in enumerate(cols):
        for g, dx in (("agent", -0.29), ("former", 0), ("parasite", 0.29)):
            d = D[(D.group == g) & (D.epoch == 1499)]
            v, b = d[col].values, d[null].mean()
            q = ax.violinplot(v, [x + dx], widths=.27, showextrema=False)["bodies"][0]
            y = q.get_paths()[0].vertices; y[:, 1] = y[:, 1].clip(v.min(), v.max())
            q.set_facecolor(COL[g]); q.set_edgecolor(COL[g]); q.set_alpha(.3); q.set_linewidth(1.4)
            ax.scatter(x + dx + rng.uniform(-.045, .045, len(v)), v, s=26, color=COL[g], edgecolor="white", linewidth=.6, zorder=3, clip_on=False)
            ax.plot([x + dx - .11, x + dx + .11], [np.nanmean(v)] * 2, color="black", lw=3, zorder=4)
            ax.plot([x + dx - .13, x + dx + .13], [b] * 2, color="0.35", lw=2, ls=(0, (1.5, 1)), zorder=4)


def legend(ax):
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[g], ms=7, label=NAME[g]) for g in ("agent", "former", "parasite")]
    h += [plt.Line2D([], [], color="black", lw=3, label="mean"), plt.Line2D([], [], color="0.35", lw=2, ls=(0, (1.5, 1)), label="mismatched goals")]
    ax.legend(handles=h, frameon=False, fontsize=13, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.02), columnspacing=1, handletextpad=.4, handlelength=1.4)


fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6))
rng = np.random.default_rng(0)
violins(ax, [("objects_per_goal", "objects_per_goal0")], rng); violins(bx, [("goals_on_object", "goals_on_object0")], rng)
for a in (ax, bx): a.set_xticks([-.29, 0, .29], ["active agent", "former parasite", "parasite"])
ax.set_ylim(0, 11); ax.set_yticks(range(0, 10, 3)); ax.set_ylabel("number of objects (of 9)"); ax.set_title("a  Objects on which a goal is achieved", loc="left", fontsize=20); legend(ax)
bx.set_ylim(0, max(6, np.ceil(D[D.epoch == 1499].goals_on_object.max()))); bx.set_ylabel("number of goals"); bx.set_title("b  Goals achieved on an object", loc="left", fontsize=20)
save(fig, "fig_goals_objects")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6))
rng = np.random.default_rng(0)
violins(ax, [("specific_m_own", "specific1_own"), ("specific_m_other_used", "specific1_other_used")], rng)
ax.set_xticks([0, 1], ["own goal", "other goals"])
ax.set_ylabel("fraction of episodes"); ax.set_title("a  Goals achieved, end of training", loc="left", fontsize=20); legend(ax)
lines(bx, "specific_m_other_used", "specific1_other_used", EP)
bx.set_xlim(0, 1499); bx.set_xticks([50, 250, 500, 1000, 1499]); bx.set_ylabel("fraction of episodes")
bx.set_title("b  Other goals achieved during training", loc="left", fontsize=20); bx.legend(frameon=False, fontsize=13, ncol=2, loc="upper left")
for a in (ax, bx): a.set_ylim(0, 1.2); a.set_yticks(np.arange(0, 1.01, .2))
save(fig, "fig_goals_achieved")

fig, bx = plt.subplots(figsize=(7, 5.5))
lines(bx, "flex_copies_used", "flex1_copies_used", [e for e in EP if e <= 500])
bx.set_xlim(0, 500); bx.set_xticks([50, 100, 250, 500]); bx.set_ylim(0, max(.5, 1.4 * D[D.epoch <= 500].groupby(["group", "epoch"]).flex_copies_used.mean().max())); bx.set_ylabel("fraction of object copies"); bx.legend(frameon=False, fontsize=13, ncol=2, loc="upper left")
save(fig, "fig_copies_flexible")
