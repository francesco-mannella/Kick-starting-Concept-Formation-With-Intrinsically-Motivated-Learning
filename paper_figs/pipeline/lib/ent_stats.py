from config import SEEDS
from config import STUDY, SWEEP, AN, OUT
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

BASE = AN / "ent/mind2"


def H(*a):
    c = np.zeros(len(a[0]), dtype=np.int64)
    for x in a:
        c = c * 1000 + np.unique(x, return_inverse=True)[1]
    p = np.bincount(np.unique(c, return_inverse=True)[1]) / len(c)
    return -(p * np.log2(p)).sum()


def cmi(T, G, C):
    return H(T, C) + H(G, C) - H(T, G, C) - H(C)


def shuffle_within(G, C, rng):
    out = G.copy()
    for v in np.unique(C):
        m = np.where(C == v)[0]
        out[m] = G[rng.permutation(m)]
    return out


def first_goal(j, event):
    """Joints from step 50 to the end of the first goal (block of 5 steps with the first match event, or step 150), resampled to 20 points."""
    n = np.where(event >= 0, np.minimum((event // 5 + 1) * 5 - 50, 100), 100) + 1
    u = np.linspace(0, 1, 20)
    return np.stack([np.stack([np.interp(u, np.linspace(0, 1, k), c) for c in x[:k].T], 1) for x, k in zip(j, n)])


def types(j, n_init):
    x = (j - j.mean((0, 1))) / np.maximum(j.std((0, 1)), 1e-6)
    return KMeans(8, n_init=n_init, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(len(j), -1)))


def visual_groups(w):
    return KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w.T))


def job(sweep, seed, epoch, per_cell):
    d = np.load(BASE / f"rec_{sweep}" / f"{seed}_{epoch:06d}_{per_cell}.npz")
    last = np.load(BASE / f"rec_{sweep}" / f"{seed}_001499_40.npz")
    node, j = d["node"], first_goal(d["joints"], d["own_t"]).astype(np.float32).astype(float)
    C = visual_groups(d["visual"])[node]
    G = KMeans(9, n_init=50, random_state=0).fit_predict(d["policy"].T)[node]
    obj = np.unique([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], np.round(d["rot0"] / (np.pi / 8)))], return_inverse=True)[1]
    idx = np.where(d["own_t"] >= 0)[0]
    row = dict(seed=seed, epoch=epoch, per_cell=per_cell, n_event=len(idx))
    row["ari_size"] = adjusted_rand_score(d["ctx"], C)
    if len(idx) < 100:
        return row, None
    rng = np.random.default_rng(seed * 10000 + epoch)
    n_sub = 100 if per_cell == 40 else 60
    Cfix = visual_groups(last["visual"])[node]
    acc = []
    for _ in range(n_sub):
        s = rng.choice(idx, 100, replace=False)
        T, c, g = types(j[s], 5), C[s], G[s]
        r = dict(H_T_C=H(T, c) - H(c), I=cmi(T, g, c), H_T_GC=H(T, g, c) - H(g, c), H_G_C=H(g, c) - H(c),
                 I_null=cmi(T, shuffle_within(g, c, rng), c), I_obj=cmi(T, g, obj[s]), I_fixed=cmi(T, g, Cfix[s]))
        acc.append(r)
    row.update(pd.DataFrame(acc).mean().to_dict())
    share = None
    if epoch == 1499:
        acc = []
        for _ in range(100):
            s = rng.choice(idx, 100, replace=False)
            T, c = types(j[s], 10), C[s]
            cs = rng.permutation(c)
            acc.append(dict(H_C_T=H(c, T) - H(T), H_T_C=H(T, c) - H(c), H_C=H(c), H_T=H(T), null_C_T=H(cs, T) - H(T), null_T_C=H(T, cs) - H(cs)))
        share = dict(seed=seed, **pd.DataFrame(acc).mean().to_dict())
        share["ari_rot"] = adjusted_rand_score(obj % 3, C)
        share["ari_size"] = row["ari_size"]
    return row, share


if __name__ == "__main__":
    sweep = sys.argv[1]
    jobs = [(sweep, s, e, 40) for s in SEEDS for e in (250, 500, 1000, 1499)]
    jobs += [(sweep, s, e, 120) for s in SEEDS for e in (50, 100, 150, 200, 250)]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        res = list(pool.map(job, *zip(*jobs)))
    pd.DataFrame([r for r, _ in res]).to_csv(OUT / "tables" / f"sources_{sweep}.csv", index=False, float_format="%.4f")
    pd.DataFrame([s for _, s in res if s]).to_csv(OUT / "tables" / f"sharing_{sweep}.csv", index=False, float_format="%.4f")
    print("STATS DONE", flush=True)
