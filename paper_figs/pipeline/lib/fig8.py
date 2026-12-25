from config import OUT, LAST, upto
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

d = pd.read_csv(OUT / "tables/sharing_gray.csv").rename(columns=dict(H_C_T="H_O_T", H_T_C="H_T_O", H_C="H_O", null_C_T="null_O_T", null_T_C="null_T_O"))
x, y = d.H_O_T.values, d.H_T_O.values
hO, nx, ny = d.H_O.mean(), d.null_O_T.mean(), d.null_T_O.mean()
plt.rcParams.update({"font.size": 16})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.0), gridspec_kw=dict(width_ratios=[1, 1.05]))
ax.add_patch(Ellipse((x.mean(), y.mean()), 2 * x.std(ddof=1), 2 * y.std(ddof=1), fill=False, ec="0.55", lw=2.5, zorder=2))
ax.scatter(x, y, s=130, fc="white", ec="#123f7a", lw=1.6, zorder=3, label="replications")
ax.scatter([x.mean()], [y.mean()], s=220, c="#123f7a", zorder=4, label="mean")
ax.plot([], [], color="0.55", lw=2.5, label="$\\pm$ sd")
for cx, cy in ((0, 0), (hO, 0), (nx, ny)):
    ax.plot(cx, cy, "x", color="black", ms=13, mew=3, clip_on=False, zorder=5)
ax.text(0.08, 0.1, "each visual group\nits own movement", va="bottom", ha="left", fontsize=14)
ax.text(hO - 0.08, 0.1, "one movement\nfor all groups", va="bottom", ha="right", fontsize=14)
ax.text(nx + 0.1, ny, "movement unrelated\nto the group", va="center", ha="left", fontsize=14)
ax.set_xlim(0, 3.2); ax.set_ylim(0, 3.0)
ax.set_xlabel("visual groups per movement  $H(C\\,|\\,T)$ (bits)")
ax.set_ylabel("movements per visual group  $H(T\\,|\\,C)$ (bits)")
ax.set_title(f"a  Epoch {LAST}", loc="left", fontsize=20)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=14)

p = pd.read_csv(OUT / "tables/sources_gray.csv").rename(columns=dict(H_T_GC="H_T_GO"))
p = p[p.per_cell == p.epoch.map(lambda e: 120 if e < 250 else 40)]
print(p.groupby("epoch")[["I", "I_null", "H_T_GO", "n_event"]].agg(["mean", "count"]).round(3).to_string())
print(d.drop(columns="seed").agg(["mean", "std"]).round(2).T.to_string())
eps = upto(50, 100, 150, 200, 250, 500, 1000); pos = np.array(eps)
def curve(col, **kw):
    m = np.array([p[p.epoch == e][col].mean() for e in eps]); s = np.array([p[p.epoch == e][col].std(ddof=1) for e in eps])
    bx.fill_between(pos, m - s, m + s, color=kw["color"], alpha=0.15, lw=0)
    bx.plot(pos, m, **kw)
curve("I", color="#123f7a", marker="o", ms=9, lw=2.5, label="$I(T;G\\,|\\,C)$")
curve("I_null", color="0.5", marker="s", ms=7, lw=2, ls="--", label="$I(T;G\\,|\\,C)$, goals shuffled")
curve("H_T_GO", color="#35c48e", marker="^", ms=9, lw=2.5, label="$H(T\\,|\\,G,C)$")
bx.set_xticks(upto(50, 250, 500, 1000)); bx.set_xlim(0, LAST * 1.2)
bx.set_xlabel("training epoch"); bx.set_ylabel("bits")
bx.set_ylim(0, 1.6)
bx.axvline(250, color="0.8", lw=1, zorder=0)
bx.set_title("b  During training", loc="left", fontsize=20)
bx.legend(frameon=False, loc="upper left", fontsize=14)
for a in (ax, bx):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
(OUT / "fig8").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig8/fig_type_entropy.png", dpi=300)
fig.savefig(OUT / "fig8/fig_type_entropy.svg")
