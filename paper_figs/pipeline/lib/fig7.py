import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from config import OUT

DARK, LIGHT, ORANGE, SAND, INK, MUTE = "#123f7a", "#35c48e", "#e0621f", "#f2ab6b", "#191919", "#666666"
COL = {("agent", "C9"): DARK, ("agent", "G9"): LIGHT, ("parasite", "C9"): ORANGE, ("parasite", "G9"): SAND}
NAME = {"C9": "condition  I(C;E)", "G9": "goal  I(G;E)"}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 16, "axes.linewidth": 1.0})
p = pd.read_csv(OUT / "emp/touch_E_epochs.csv"); p = p[p.E == "map_first"].rename(columns={"C": "C9", "C0": "C90", "G": "G9", "G0": "G90"})
d = p[p.epoch == 1499]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.18))

ticks = []
for j, v in enumerate(("C9", "G9")):
    for m, who in enumerate(("agent", "parasite")):
        e, pos, c = d[d.who == who], 2.4 * j + m, COL[who, v]
        vals = e[v].values
        o = ax.violinplot([vals], positions=[pos], widths=0.8, showextrema=False)
        for q in o["bodies"]:
            q.set_facecolor(c); q.set_edgecolor(c); q.set_alpha(0.3); q.set_linewidth(1.6)
        ax.scatter(pos + rng.uniform(-0.1, 0.1, len(vals)), vals, s=60, color=c, edgecolor="white", linewidth=0.8, zorder=4, clip_on=False)
        ax.plot([pos - 0.28, pos + 0.28], [vals.mean()] * 2, color=INK, lw=3.5, zorder=5, solid_capstyle="butt")
        ax.plot([pos - 0.4, pos + 0.4], [e[v + "0"].mean()] * 2, color=MUTE, lw=2, ls=(0, (1, 1)), zorder=6)
        ax.plot([pos - 0.45, pos + 0.45], [e.HE.mean()] * 2, color=MUTE, lw=2, ls=(0, (4, 3)), zorder=6)
        ax.text(pos - 0.45, e.HE.mean() + 0.02, "H(E)", ha="left", va="bottom", fontsize=13, color=MUTE)
        ticks.append((pos, who))
    ax.text(2.4 * j + 0.5, -0.12, NAME[v], ha="center", va="top", fontsize=16, fontweight="bold", transform=ax.get_xaxis_transform())
ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
ax.set_xlim(-0.7, 4.1); ax.set_ylim(0, max(2.6, 1.15 * d.groupby("who").HE.mean().max(), 1.05 * d[["C9", "G9"]].max().max())); ax.set_ylabel("bits")
ax.set_title("a  Epoch 1499", loc="left", fontsize=20)

q = p[p.epoch <= 500]
x = sorted(q.epoch.unique()); peak = 0
bx.axvline(50, color="0.85", lw=1.2, zorder=0)
for who, ls in (("agent", "-"), ("parasite", "--")):
    for v, m in (("C9", "o"), ("G9", "s")):
        g, c = q[q.who == who].groupby("epoch"), COL[who, v]
        mu, se = g[v].mean().values, g[v].sem().values
        peak = max(peak, (mu + se).max())
        bx.fill_between(x, mu - se, mu + se, color=c, alpha=0.15, lw=0)
        bx.plot(x, mu, color=c, marker=m, ms=8, lw=2.8, ls=ls, clip_on=False, zorder=3, label=f"{who}, {NAME[v]}")
        bx.plot(x, g[v + "0"].mean().values, color=c, lw=1.6, ls=":")
bx.set_xticks(range(0, 501, 100)); bx.set_xlim(0, 500); bx.set_ylim(0, max(1, 1.05 * peak))
bx.set_xlabel("training epoch"); bx.set_ylabel("bits")
bx.set_title("b  During training", loc="left", fontsize=20)
h, l = bx.get_legend_handles_labels()
fig.legend(h + [Line2D([], [], color=MUTE, lw=1.6, ls=":")], l + ["shuffled null"], frameon=False, loc="lower center", bbox_to_anchor=(0.76, 0.0), ncol=2, fontsize=13)
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e6e6e6", lw=1.0); a.set_axisbelow(True)
fig.subplots_adjust(left=0.055, right=0.99, top=0.92, bottom=0.29)
b = bx.get_position(); bx.set_position([b.x0, b.y0, b.width - 0.01, b.height])
for x in ("pdf", "svg", "png"): fig.savefig(OUT / f"emp/fig_empowerment.{x}", dpi=110)
