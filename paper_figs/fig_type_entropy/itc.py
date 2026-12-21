import sys
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
B = "/home/fmannella/tmp/kss/fig7_backup/scratchpad/"
LAB = {}
for f in ("vis9_early_a.txt", "vis9_early_b.txt", "vis9_late.txt"):
    for l in open(B + f):
        s, e, v = l.split(); LAB[(int(s), int(e))] = np.array(list(map(int, v)))
for l in open(B + "visproto_labels.txt"):
    s, k, v = l.split()
    if k == "9": LAB[(int(s), 1499)] = np.array(list(map(int, v)))
def H(a):
    p = np.unique(a, return_counts=True)[1] / len(a)
    return -(p * np.log2(p)).sum()
E = int(sys.argv[1])
rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    if E <= 200:
        d = np.load(f"early/ev/agent_{seed}_{E:06d}.npz"); node = np.load(f"gsplit/goal/agent_{seed}_{E:06d}.npz")["node"].astype(int)
        j, own = d["joints"].astype(float), d["own_t"]
    else:
        d = np.load(f"types_ep/g/agent_{seed}_{E:06d}.npz"); a = np.load(f"types_ep/a/aff_{seed}.npz")
        j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
        own = np.load(f"types_ep/ev/agent_{seed}_{E:06d}.npz")["own_t"]
        node = np.round(d["goal_xy"].reshape(360, 149, 2)[:, 0].astype(float)).astype(int) @ [10, 1]
    C = LAB[(seed, E)][node]; idx = np.where(own >= 0)[0]
    acc = []
    for _ in range(60):
        s = rng.choice(idx, 100, replace=False)
        x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
        T = KMeans(8, n_init=5, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(100, -1)))
        mi = lambda c: H(T) + H(c) - H(T * 1000 + c)
        acc.append((H(C[s]), H(T), mi(C[s]), mi(rng.permutation(C[s]))))
    r = np.mean(acc, 0); rows.append((*r, r[2] - r[3]))
r = np.array(rows)
np.save(f"/tmp/claude-1000/itc_{E}.npy", r)
print(E, "H(C) %.2f H(T) %.2f I(T;C) %.2f null %.2f above %.2f" % tuple(r.mean(0)))
