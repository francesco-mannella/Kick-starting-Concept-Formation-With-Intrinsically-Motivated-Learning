import os
DS = int(os.environ["DEMO_SEED"])
from config import SEEDS
from config import OUT
from goal_paths import groups, merged, ranks
import io
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from scipy.stats import wilcoxon
from skimage.color import lab2rgb, rgb2lab

(OUT / "supp").mkdir(parents=True, exist_ok=True)
OUT = str(OUT / "supp") + "/"
from config import OUT as S
df = pd.read_csv(S / "seq/seq_stats.csv")
mg = pd.read_csv(S / "seq/seq_stats2.csv")
d = json.loads((S / f"seq/demo_{DS}.json").read_text())
assert len(df) == len(SEEDS) and d["stored"] == d["rerun"]
df.merge(mg, on="seed", suffixes=("_all", "")).to_csv(OUT + "fig_goal_sequences.csv", index=False)
OBS, NUL = "#123f7a", "#c9c8c4"
G = np.array(d["G"])
rank = ranks(G)
ends = np.array([rgb2lab(np.array(to_rgb(c))[None, None])[0, 0] for c in ("#f4edd9", "#8aa2bd")])
greys = np.clip(lab2rgb((ends[0] + (ends[1] - ends[0]) * np.linspace(0, 1, 9)[:, None])[None])[0], 0, 1)


def paired(a, cols, labels, ylabel, df=df, nulls=True):
    x = np.arange(len(cols))
    for i, c in enumerate(cols):
        obs, ref = df[c].dropna().to_numpy(), df[c + "_null"].dropna().to_numpy()
        for off, v, colour, name in ((-0.2, obs, OBS, "observed"), (0.2, ref, "#b4b2ac", "shuffled")):
            body = a.violinplot(v, positions=[x[i] + off], widths=0.36, showextrema=False)["bodies"][0]
            body.set(facecolor=colour, edgecolor=colour, alpha=0.75, label=None if i else name)
            a.scatter(np.full(len(v), x[i] + off), v, s=7, color="#111", lw=0, alpha=0.6, zorder=3)
            a.plot([x[i] + off - 0.13, x[i] + off + 0.13], [v.mean()] * 2, color="#111", lw=2, zorder=4)
        if nulls:
            p = wilcoxon((df[c] - df[c + "_null"]).dropna()).pvalue
            mark = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            top = max(df[c].max(), df[c + "_null"].max())
            h = 0.02 * max(df[v].max() for v in cols)
            a.plot([x[i] - 0.2, x[i] - 0.2, x[i] + 0.2, x[i] + 0.2], [top + h, top + 2 * h, top + 2 * h, top + h], color="#333", lw=0.9)
            a.text(x[i], top + 2 * h, mark, ha="center", va="bottom", fontsize=11)
            print("sig", c, round(p, 4), mark)
    a.set_xticks(x, labels)
    a.set_ylabel(ylabel)
    a.spines[["top", "right"]].set_visible(False)


fig = plt.figure(figsize=(10, 9.4))
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.66])
ax = [fig.add_subplot(gs[r, 3 * c:3 * c + 3]) for r in range(2) for c in range(2)]
for off, table, cols, colour, name in ((-0.2, df, "n", "#9eb0c2", "all goals"), (0.2, mg, "m", OBS, "repeats merged")):
    for c in range(4):
        f = table[f"{cols}{c + 1}"] / 360
        ax[0].bar(c + off, f.mean(), 0.38, color=colour, label=None if c else name)
        ax[0].errorbar(c + off, f.mean(), f.std(), color="#333", lw=1, capsize=2)
ax[0].set_xticks(range(4), ["1", "2", "3", "4 or more"])
ax[0].set_xlabel("goals in the episode")
ax[0].set_ylabel("fraction of episodes")
ax[0].spines[["top", "right"]].set_visible(False)
paired(ax[1], ["same_node", "same_C", "same_G"], ["same node", "same C", "same G"], "fraction of consecutive goal pairs")
P = ["AAA", "AAB", "ABA", "ABB", "ABC"]
paired(ax[2], ["H_Cnext", "I_G"], [r"H($C_{k+1}$ | $C_k$)", r"I($G_{k+1}$; $G_k$ | $C_{k+1}$)"], "bits", df=mg)
paired(ax[3], ["nmi_C1", "nmi_G1", "nmi_obj"], [r"I($K_{23}$; $C_1$)", r"I($K_{23}$; $G_1$)", r"I($K_{23}$; $O$)"], "normalized information (0 to 1)", df=mg)
titles = ["a  Goals per episode", "b  Consecutive goals, all", "c  Information, distinct goals", "d  Information between goal 1 and goals 2, 3"]
for a, t in zip(ax, titles):
    a.set_title(t, loc="left", fontsize=12)
    a.set_ylim(0, a.get_ylim()[1] * (1.25 if a is ax[3] else 1.12))
    a.legend(frameon=False, fontsize=8.5)

seqs = json.loads((S / f"seq/seq_{DS}.json").read_text())["seqs"]
rng = np.random.default_rng(0)
low = gs[2, :].subgridspec(1, 7, wspace=0.12)
region = [np.where(rank[G] == k)[0] for k in range(9)]
for i, (path, eps) in enumerate(groups(seqs, G)[:7]):
    a = fig.add_subplot(low[i])
    for n in range(100):
        a.add_patch(Rectangle((n % 10, n // 10), 1, 1, fc=greys[rank[G[n]]], ec="white", lw=0.3))
    for k, ns in enumerate(region):
        c = np.stack([ns % 10, ns // 10], 1) + 0.5
        a.text(*c[((c - c.mean(0)) ** 2).sum(1).argmin()], f"G{k + 1}", ha="center", va="center", fontsize=6, color="#777")
    for e in eps:
        s = np.array(merged(seqs[e]))
        xy = np.stack([s % 10, s // 10], 1) + 0.5 + rng.uniform(-0.22, 0.22, (len(s), 2))
        a.plot(*xy.T, color=OBS, lw=0.7, alpha=0.4)
        a.scatter(*xy[0], s=9, fc="white", ec="#35803a", lw=0.7, zorder=3)
        a.scatter(*xy[-1], s=14, marker="*", color="#c0392b", lw=0, zorder=4)
    a.set(xlim=(0, 10), ylim=(0, 10), aspect="equal", xticks=[], yticks=[])
    a.set_title("\u2013".join(f"G{v}" for v in path) + f"\n{len(eps)} episodes", loc="left", fontsize=9)
    row = a if i == 0 else row
    print("group", path, len(eps))
fig.tight_layout()
fig.text(row.get_position().x0, row.get_position().y1 + 0.042, "e  Episodes that visit the same goal regions in the same order (returns to a region allowed)", fontsize=12, va="bottom")
fig.savefig(OUT + "fig_goal_sequences.png", dpi=200)
plt.close(fig)

segs = d["segs"]
start = 0
for g in segs:
    g["t0"], g["t1"] = start, start + g["t1"]
    start = g["t1"] + 1
assert start == d["rows"]
K = len(segs)
fig, axes = plt.subplots(3, K, figsize=(3 * K, 8.2), gridspec_kw={"height_ratios": [1.15, 1, 1]}, squeeze=False)
START = "#1e9bf0"
arm = ["Base", "Arm1", "Arm2", "Arm3", "Claw11", "Claw12", "Claw21", "Claw22"]
pts = np.concatenate([np.array(p) for s in segs for st in s["steps"] for n in arm + ["movable", "still", "controllable", "triangle", "disc", "square"] for p in st.get(n, [])])
lo, hi = pts.min(0) - 0.5, pts.max(0) + 0.5
half = (hi - lo).max() / 2
mid = (lo + hi) / 2
cg = np.unique([s["C"] for s in segs]).tolist()
for k, s in enumerate(segs):
    a = axes[0, k]
    n = len(s["steps"])
    steps = s["steps"] if k == 0 else [segs[k - 1]["steps"][-1]] + s["steps"][1:]
    for i, st in enumerate(steps):
        first, last = i == 0, i == n - 1
        colour = "#111" if last else START if first else "#8a8a8a"
        alpha = 1 if first or last else 0.18
        z = 3 if first else 2 if last else 1
        for name in arm:
            for p in st[name]:
                a.add_patch(Polygon(p, closed=True, fc="#111" if last else "none", ec=colour, lw=2 if first else 1 if last else 0.6, alpha=alpha, zorder=z))
        for p in next(st[n] for n in ("movable", "still", "controllable", "triangle", "disc", "square") if n in st):
            a.add_patch(Polygon(p, closed=True, fc="#e8b04a" if last else "none", ec=START if first else "#9a6a10", lw=1 if first or last else 0.4, alpha=1 if last else 0.7 if first else 0.2))
    a.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half), aspect="equal", xticks=[], yticks=[])
    if k == 0:
        a.legend(handles=[Polygon([[0, 0]], fc="none", ec=START, lw=2, label="start"), Polygon([[0, 0]], fc="#111", ec="#111", label="end")], loc="upper left", frameon=False, fontsize=9)
    a.set_title(f"goal {k + 1}:  t = {s['t0']} to {s['t1']}\ntouch on {s['touch_steps']} steps", fontsize=10)
    a = axes[1, k]
    for m in range(100):
        a.add_patch(Rectangle((m % 10, m // 10), 1, 1, fc=greys[rank[G[m]]], ec="white", lw=0.5))
    for j in range(k + 1):
        m = segs[j]["node"]
        a.add_patch(Rectangle((m % 10, m // 10), 1, 1, fc="none", ec="#c0392b" if j == k else "#123f7a", lw=2.5 if j == k else 1.2))
    a.set(xlim=(0, 10), ylim=(0, 10), aspect="equal", xticks=[], yticks=[])
    a.set_title(f"goal node, region G{rank[s['G']] + 1}", fontsize=10)
    a = axes[2, k]
    a.imshow(np.clip(np.array(s["visual"]).reshape(24, 24), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="none")
    a.set(xticks=[], yticks=[])
    a.set_title(f"visual prototype, group C{cg.index(s['C']) + 1}", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "fig_goal_sequence_demo.png", dpi=200)

print("episode", d["episode"], "obj", d["obj"], [(s["node"], s["t0"], s["t1"], cg.index(s["C"]) + 1, int(rank[s["G"]]) + 1, s["touch_steps"]) for s in segs])
print(df[["mean_goals", "dur_done", "same_node", "same_node_null", "same_C", "same_C_null", "same_G", "same_G_null"]].agg(["mean", "min", "max"]).T.round(3).to_string())
print(mg.drop(columns="seed").agg(["mean", "min", "max"]).T.round(3).to_string())
for table, names in ((df, ["same_node", "same_C", "same_G"]), (mg, ["H_Cnext", "I_G", "nmi_C1", "nmi_G1", "nmi_obj", "pat_node_ABA", "pat_node_ABC"] + [f"pat_{v}_{p}" for v in "CG" for p in P])):
    for c in names:
        dif = table[c] - table[c + "_null"]
        print(c, "p", round(wilcoxon(dif).pvalue, 4), "up", int((dif > 0).sum()), "down", int((dif < 0).sum()))
