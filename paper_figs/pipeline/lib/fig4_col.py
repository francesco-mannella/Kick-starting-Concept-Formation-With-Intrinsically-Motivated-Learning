import pickle
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from scipy.ndimage import label
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

d = pickle.load(open("fig4_roll.pkl", "rb"))
P, layers, glyphs = d["policy"].T, d["layers"], d["glyphs"]
side = int(round(len(P) ** 0.5))
thin = 10 / side
fits = {k: KMeans(k, n_init=50, random_state=0).fit_predict(P) for k in range(6, 11)}
sil = {k: silhouette_score(P, y) for k, y in fits.items()}
import sys
k, variant = 6, int(sys.argv[1])
y = fits[k]
size = np.bincount(y)
from matplotlib.colors import to_rgb
from matplotlib import colormaps
from skimage.color import rgb2lab
ends = {1: ("#f2f5f9", "#8ea9c6"), 3: ("#f1f6f3", "#8fb3a5")}
if variant == 2:
    from skimage.color import lab2rgb
    lab = np.array([rgb2lab(np.array(to_rgb(c))[None, None])[0, 0] for c in ("#f4edd9", "#8aa2bd")])
    pal = np.clip(lab2rgb((lab[0] + (lab[1] - lab[0]) * np.linspace(0, 1, k)[:, None])[None])[0], 0, 1)
else:
    lo, hi = np.array(to_rgb(ends[variant][0])), np.array(to_rgb(ends[variant][1]))
    pal = lo + (hi - lo) * np.linspace(0, 1, k)[:, None]
print("L* from largest to smallest group", rgb2lab(pal[None])[0, :, 0].round(1).tolist())
colour = np.empty((k, 3))
colour[np.argsort(-size, kind="stable")] = pal
region = y.reshape(side, side)
print("silhouette", {j: round(float(v), 3) for j, v in sil.items()}, "k", k)
print("sizes", sorted(size.tolist(), reverse=True), "components", [int(label(region == c)[1]) for c in np.argsort(-size, kind="stable")])

unions = [np.vstack([q for s in n.values() for q in s["polygons"].values()]) for n in glyphs]
extent = max(np.ptp(u, axis=0).max() for u in unions)
mids = [(u.max(0) + u.min(0)) / 2 for u in unions]
print("largest per-cell movement extent", round(float(extent), 2))

fig = plt.figure(figsize=(6, 6))
ax = fig.add_axes([0.008, 0.008, 0.984, 0.984])
ghost = np.linspace(0.12, 0.45, len(layers) - 1)
for j, node in enumerate(glyphs):
    r, c = divmod(j, side)
    ax.add_patch(Rectangle((c, r), 1, 1, fc=colour[y[j]], ec="none", zorder=1))
    for i, step in enumerate(layers):
        last = i == len(layers) - 1
        for name, q in node[step]["polygons"].items():
            xy = (q - mids[j]) * 0.92 / extent + [c + 0.5, r + 0.5]
            lw = (1.0 if name.startswith("Claw") else 0.8) if last else 0.4
            lw *= thin
            ax.add_patch(Polygon(xy, closed=True, fc="black", ec="black", lw=lw, joinstyle="round", alpha=1.0 if last else ghost[i], zorder=3 + i))

border = dict(c="black", lw=2.0 * max(thin, 0.7), solid_capstyle="projecting", zorder=10, clip_on=False)
for r in range(side + 1):
    ax.plot([0, side], [r, r], c="#a8a8a8", lw=0.35 * thin, zorder=2)
    ax.plot([r, r], [0, side], c="#a8a8a8", lw=0.35 * thin, zorder=2)
for r in range(side):
    for c in range(side):
        for dr, dc, xs, ys in ((0, 1, [c + 1, c + 1], [r, r + 1]), (1, 0, [c, c + 1], [r + 1, r + 1])):
            if r + dr < side and c + dc < side:
                if region[r, c] != region[r + dr, c + dc]:
                    ax.plot(xs, ys, **border)
ax.add_patch(Rectangle((0, 0), side, side, fill=False, ec="black", lw=1.2, zorder=12, clip_on=False))
ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_aspect("equal"); ax.set_axis_off()
for ext in ("png", "pdf"):
    fig.savefig(f"fig4_col{variant}_k6.{ext}", dpi=600, facecolor="white")
