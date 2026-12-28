import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from scipy.ndimage import label
from skimage.color import lab2rgb, rgb2lab
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import SWEEP

SEED, K = int(sys.argv[1]), 9
V = np.load(SWEEP / f"parasite_{SEED}/simulations/parasite_{SEED}/storage/001499/weights.npy", allow_pickle=True)[0]["visual"].T[:100]
agent, parasite = (pickle.load(open(f"roll_{who}.pkl", "rb")) for who in ("agent", "parasite"))
lab = np.array([rgb2lab(np.array(to_rgb(c))[None, None])[0, 0] for c in ("#f4edd9", "#8aa2bd")])
pal = np.clip(lab2rgb((lab[0] + (lab[1] - lab[0]) * np.linspace(0, 1, K)[:, None])[None])[0], 0, 1)


def unions(d):
    return [np.vstack([q for s in node.values() for q in s["polygons"].values()]) for node in d["glyphs"]]


def extent(d):
    return max(np.ptp(u, axis=0).max() for u in unions(d))


def base(ax, x, title):
    y = KMeans(K, n_init=50, random_state=0).fit_predict(x)
    size, region = np.bincount(y), y.reshape(10, 10)
    order = np.argsort(-size, kind="stable")
    colour = np.empty((K, 3))
    colour[order] = pal
    print(title, "sizes", size[order].tolist(), "components", [int(label(region == c)[1]) for c in order], "silhouette", round(float(silhouette_score(x, y)), 3))
    for r in range(11):
        ax.plot([0, 10], [r, r], c="#a8a8a8", lw=0.35, zorder=2)
        ax.plot([r, r], [0, 10], c="#a8a8a8", lw=0.35, zorder=2)
    for r in range(10):
        for c in range(10):
            for dr, dc, xs, ys in ((0, 1, [c + 1, c + 1], [r, r + 1]), (1, 0, [c, c + 1], [r + 1, r + 1])):
                if r + dr < 10 and c + dc < 10 and region[r, c] != region[r + dr, c + dc]:
                    ax.plot(xs, ys, c="black", lw=2.0, solid_capstyle="projecting", zorder=10, clip_on=False)
    ax.add_patch(Rectangle((0, 0), 10, 10, fill=False, ec="black", lw=1.2, zorder=12, clip_on=False))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_axis_off()
    ax.text(0, 10.15, title, fontsize=17, va="bottom", ha="left")
    return colour[y]


def visual(ax, title):
    fill = base(ax, PCA(10, random_state=0).fit_transform(V), title)
    for j in range(100):
        r, c = divmod(j, 10)
        ax.imshow(np.clip(V[j].reshape(24, 24), 0, 1)[..., None] * fill[j], extent=(c, c + 1, r, r + 1), origin="lower", interpolation="none", zorder=1)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)


def policy(ax, d, scale, title):
    fill, layers = base(ax, d["policy"].T[:100], title), d["layers"]
    ghost = np.linspace(0.12, 0.45, len(layers) - 1)
    for j, (node, u) in enumerate(zip(d["glyphs"], unions(d))):
        r, c = divmod(j, 10)
        ax.add_patch(Rectangle((c, r), 1, 1, fc=fill[j], ec="none", zorder=1))
        mid = (u.max(0) + u.min(0)) / 2
        for i, step in enumerate(layers):
            last = i == len(layers) - 1
            for name, q in node[step]["polygons"].items():
                lw = (1.0 if name.startswith("Claw") else 0.8) if last else 0.4
                ax.add_patch(Polygon((q - mid) * 0.92 / scale + [c + 0.5, r + 0.5], closed=True, fc="black", ec="black", lw=lw, joinstyle="round", alpha=1.0 if last else ghost[i], zorder=3 + i))


def page(name, *panels):
    fig = plt.figure(figsize=(12.4, 6.5))
    for x, (draw, *args) in zip((0.008, 0.508), panels):
        draw(fig.add_axes([x, 0.012, 6 / 12.4, 6 / 6.5]), *args)
    for ext in ("png", "svg"):
        fig.savefig(f"{name}.{ext}", dpi=400, facecolor="white")


scale = max(extent(agent), extent(parasite))
page("fig4_policy_map", (visual, "a  Visual map"), (policy, agent, extent(agent), "b  Policy map"))
page("fig_policy_map_parasite", (policy, agent, scale, "a  Active agent"), (policy, parasite, scale, "b  Parasite"))
