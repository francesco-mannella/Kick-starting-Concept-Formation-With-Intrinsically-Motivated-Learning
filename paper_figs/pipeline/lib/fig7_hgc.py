import sys
from pathlib import Path

src = (Path(__file__).parent / "fig_emp.py").read_text()
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from config import SEEDS, SWEEP, AN


def entropy(*v):
    p = np.unique(np.stack(v, 1), axis=0, return_counts=True)[1] / len(v[0])
    return -(p * np.log2(p)).sum()


def h_goal_given_group(seed):
    w = np.load(SWEEP / f"parasite_{seed}/simulations/parasite_{seed}/storage/001499/weights.npy", allow_pickle=True)[0]
    G = KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T)
    C = KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w["visual"].T))
    node = np.concatenate([np.load(f)["node0"] for f in sorted((AN / "emp/mind2/out2").glob(f"emp2_{seed}_001499_*.npz"))])
    return entropy(G[node], C[node]) - entropy(C[node])


HGC = float(np.mean([h_goal_given_group(s) for s in SEEDS]))
print("H(G | C)", round(HGC, 3))
mark = '        ticks += [(base, "agent"), (base + 1, "null")]\n'
assert src.count(mark) == 1
# H(G|C) at epoch 1499, mean over the 10 gray replications
src = src.replace(mark, '        a.plot([base - 0.5, base + 1.5], [' + repr(HGC) + '] * 2, color=INK, lw=2.0, ls=(0, (1, 1.2)), zorder=1)\n'
                  '        a.text(base + 1.5, ' + repr(HGC) + ' - 0.03, "H(G | C)", va="top", ha="right", fontsize=14, color=INK)\n' + mark)
exec(compile(src, "fig_emp", "exec"))
