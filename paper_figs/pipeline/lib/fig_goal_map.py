import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

from config import AN, OUT

DS = int(__import__("os").environ["DEMO_SEED"]); S = OUT / "goals"; z = np.load(AN / f"goals/map{DS}.npz"); free, obj = z["free"], z["obj"]
V = np.load(AN / f"goals/succ{DS}.npz"); M = V["success"].shape[1]; side = int(round(M ** 0.5)); thin = 10 / side; K = 1.2 if side > 10 else 1
N = np.array([np.bincount(free[obj == o], minlength=M) for o in range(9)]); main = N.argmax(1)
DARK, LIGHT = ["#8a3d0c", "#123f7a", "#14694a"], ["#f6cfa9", "#b9d3f2", "#aee3cb"]
SIZE, ROT, SIDE = ["small", "medium", "large"], ["0°", "22.5°", "45°"], [.27, .33, .39]
POS = {1: [(0, 0)], 2: [(-.23, .2), (.23, -.2)], 3: [(-.24, .23), (.24, .23), (0, -.23)]}
plt.rcParams.update({"font.size": 13})

def icon(ax, x, y, o, dark, text="", k=1.0, fs=9.5):
    a = np.radians(22.5 * (o % 3)); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * SIDE[o // 3] * k / 2 @ R.T + [x, y]
    ax.add_patch(Polygon(q, fc=(DARK if dark else LIGHT)[o // 3], ec=DARK[o // 3], lw=1, zorder=3, clip_on=False))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="white" if dark else "black", zorder=4)

W, H = 12.5, 17.6; box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes(box(.25, 8.95, 8.2, 8.2)); kx = fig.add_axes(box(8.95, 8.95, 3.4, 8.2))
fig.text(.25 / W, 17.27 / H, "a  Goals selected for each object", fontsize=20); fig.text(.25 / W, 8.4 / H, "b  Success of each goal when imposed on each object", fontsize=20)
for g in range(M):
    x, y = g % side, g // side; used = np.where(N[:, g])[0]
    ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, fc="white" if len(used) else "#ececec", ec="0.7", lw=.8))
    for (dx, dy), o in zip(POS.get(len(used), []), used): icon(ax, x + K * dx, y + K * dy, o, main[o] == g, N[o, g], k=K, fs=7 if side > 10 else 9.5)
ax.set_xlim(-.52, side - .48); ax.set_ylim(-.52, side - .48); ax.set_aspect("equal"); ax.axis("off")
kx.set_xlim(0, 3.6); kx.set_ylim(0, 12.53); kx.set_aspect("equal"); kx.axis("off")
kx.text(0, 11.6, "object", fontsize=14, weight="bold")
for j in range(3): kx.text(1.45 + .85 * j, 10.95, ROT[j], ha="center")
for i in range(3):
    kx.text(0, 10.2 - .8 * i, SIZE[i], va="center")
    for j in range(3): icon(kx, 1.45 + .85 * j, 10.2 - .8 * i, 3 * i + j, True, k=1.35)
kx.text(0, 7.3, "goal selected by the object", fontsize=14, weight="bold")
for y, d, t in ((6.6, True, "most frequently"), (5.9, False, "less frequently")):
    for i in range(3): icon(kx, .25 + .5 * i, y, 3 * i, d)
    kx.text(1.65, y, t, va="center")
kx.add_patch(Rectangle((.05, 5.0), .4, .4, fc="#ececec", ec="0.7")); kx.text(.65, 5.2, "never selected", va="center")
kx.text(0, 4.3, "number: copies of the object\n(of 40) that select the goal", va="top")
KEY = sys.argv[1] if len(sys.argv) > 1 else "success"; V = np.load(AN / f"goals/succ{DS}.npz")[KEY]
for o in range(9):
    b = fig.add_axes(box(.25 + 2.8 * (o % 3), 5.55 - 2.68 * (o // 3), 2.35, 2.35))
    im = b.imshow(V[o].reshape(side, side), origin="lower", cmap=plt.get_cmap("viridis", 11), vmin=-.05, vmax=1.05)
    for g in np.where(N[o])[0]:
        top = g == main[o]
        b.add_patch(Rectangle((g % side - .5, g // side - .5), 1, 1, fc="none", ec="white", lw=5 * thin, zorder=3 + 2 * top, clip_on=False))
        b.add_patch(Rectangle((g % side - .5, g // side - .5), 1, 1, fc="none", ec="#e3170a" if top else "black", lw=2.4 * thin, zorder=4 + 2 * top, clip_on=False))
    b.set_xticks([]); b.set_yticks([]); b.set_title(f"{SIZE[o // 3]}, {ROT[o % 3]}", loc="left", fontsize=13, pad=4)
cb = fig.colorbar(im, cax=fig.add_axes(box(9.0, 4.6, .3, 3.1)), ticks=np.arange(0, 1.01, .2)); cb.set_label("fraction of the 10 copies\non which the goal succeeds", fontsize=13); cb.outline.set_linewidth(.6)
for y, c, t in ((3.7, "#e3170a", "goal selected most\nfrequently"), (2.9, "black", "other selected goals")):
    q = fig.add_axes(box(9.0, y, .3, .3)); q.set_xticks([]); q.set_yticks([]); fig.text(9.5 / W, (y + .15) / H, t, va="center")
    for sp in q.spines.values(): sp.set(color=c, linewidth=2.6)
out = "goal_map_single" + ("" if KEY == "success" else "_" + KEY)
for o in range(9): print(SIZE[o // 3], ROT[o % 3], "min %.1f" % V[o].min(), "=1:", (V[o] == 1).sum(), "<.5:", (V[o] < .5).sum(), "selected %.2f others %.2f" % (V[o][N[o] > 0].mean(), V[o][N[o] == 0].mean()))
print("goals >=.5 on all 9:", (V >= .5).all(0).sum(), "=1 on all 9:", (V == 1).all(0).sum())
S.mkdir(parents=True, exist_ok=True)
for e in ("pdf", "svg"): fig.savefig(S / f"{out}.{e}")
fig.savefig(S / f"{out}.png", dpi=62)
