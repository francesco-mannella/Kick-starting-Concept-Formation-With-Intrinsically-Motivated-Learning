import sys, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EMPTY, STATIC = "--empty" in sys.argv, "--static" in sys.argv
COL = {"touch": "#123f7a", "posture": "#35c48e"}
MARK = {"touch": "o", "posture": "s"}
INK, MUTE, NULLC = "#191919", "#666666", "#c8c8c8"
D = "/home/fmannella/Dropbox/Projects/current/Kick-starting-Docs/figures/"
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 16, "axes.linewidth": 1.0})

late = pd.read_csv("emp2_1499_all.csv").assign(epoch=1499)
fs = [f for f in sorted(glob.glob("emp3_*.csv")) if "1499" not in f]
early = pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()
df = pd.concat([early, late.assign(mode="relearned"), late.assign(mode="fixed1499")], ignore_index=True)
epochs = [50, 100, 250, 500, 1499] if EMPTY else sorted(df.epoch.unique())
xpos = {e: i for i, e in enumerate(epochs)}


def style(a):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(axis="y", color="#e6e6e6", lw=1.0, zorder=0)
    a.set_axisbelow(True)


def violin(a, vals, pos, face, edge, alpha, marker="o"):
    v = a.violinplot([vals], positions=[pos], widths=0.8, showextrema=False)
    for b in v["bodies"]:
        b.set_facecolor(face); b.set_edgecolor(edge); b.set_alpha(alpha); b.set_linewidth(1.6); b.set_zorder(2)
    a.scatter(pos + rng.uniform(-0.1, 0.1, len(vals)), vals, s=110, marker=marker, color=edge, edgecolor="white", linewidth=1.0, zorder=4)
    a.plot([pos - 0.28, pos + 0.28], [np.mean(vals)] * 2, color=INK, lw=3.5, zorder=5, solid_capstyle="butt")


def panel_a(a):
    ticks = []
    for gi, effect in enumerate(("touch", "posture")):
        g = late[late.effect == effect].sort_values("seed")
        base = gi * 3.0
        violin(a, g.eff.values, base, COL[effect], COL[effect], 0.35, MARK[effect])
        violin(a, g.eff_null.values, base + 1, NULLC, "#8a8a8a", 0.6, MARK[effect])
        a.plot([base - 0.5, base + 1.5], [g.H_E_O.mean()] * 2, color=MUTE, lw=2.0, ls=(0, (4, 3)), zorder=1)
        a.text(base - 0.5, g.H_E_O.mean() + 0.05, "H(E | C)", va="bottom", ha="left", fontsize=14, color=MUTE)
        ticks += [(base, "agent"), (base + 1, "null")]
        a.text(base + 0.5, -0.14, effect.capitalize(), ha="center", va="top", fontsize=16, fontweight="bold", color=INK, transform=a.get_xaxis_transform())
    a.set_xticks([p for p, _ in ticks]); a.set_xticklabels([l for _, l in ticks], color=INK)
    a.set_ylabel("bits"); a.set_ylim(0, 2.0); a.set_yticks([0, 0.5, 1.0, 1.5, 2.0]); a.set_xlim(-0.7, 4.5)
    style(a)
    a.set_title("a  Epoch 1499", loc="left", fontsize=20)


def panel_b(a):
    xs = epochs
    if not EMPTY:
        for effect in ("touch", "posture"):
            c = COL[effect]
            d = df[(df.effect == effect) & (df["mode"] == "relearned")]
            g = d.groupby("epoch")["eff"]
            mu, sd = g.mean().reindex(epochs).values, g.std().reindex(epochs).values
            a.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.18 if effect == "touch" else 0.25, lw=0, zorder=1)
            for mode, ls, lw, face in (("relearned", "-", 3.0, c),):
                m = df[(df.effect == effect) & (df["mode"] == mode)].groupby("epoch")["eff"].mean().reindex(epochs)
                a.plot(xs, m.values, color=c, lw=lw, ls=ls, marker=MARK[effect], ms=10, mfc=face, mew=1.6, zorder=4)
            m = d.groupby("epoch")["eff_null"].mean().reindex(epochs)
            a.plot(xs, m.values, color=c, lw=1.6, ls=":", zorder=2)
            last = d[d.epoch == epochs[-1]]["eff"].mean()
            a.text(epochs[-1] + 50, last, effect, color=INK, fontsize=16, va="center")
    a.set_xticks([50, 250, 500, 1000, 1499])
    a.set_xlabel("training epoch"); a.set_ylabel("bits"); a.set_ylim(0, 0.8 if not EMPTY else 1)
    a.set_xlim(0, 1800)
    style(a)
    a.set_title("b  During training", loc="left", fontsize=20)


if STATIC:
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    panel_a(ax)
    fig.tight_layout()
    out = "fig_emp_static"
else:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.0), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.22))
    panel_a(ax); panel_b(bx)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.24)
    bx.legend([Line2D([], [], color=INK, lw=3.0), Line2D([], [], color=INK, lw=1.6, ls=":")],
               ["goal regions selected", "shuffled null"], loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.17), borderaxespad=0)
    out = "fig_emp_partial" if EMPTY else "fig_emp"
fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
if out == "fig_emp":
    fig.savefig(D + "fig_empowerment.svg")
print("saved", out, "epochs", epochs)
