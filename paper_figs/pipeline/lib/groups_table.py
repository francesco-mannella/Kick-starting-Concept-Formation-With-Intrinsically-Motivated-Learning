"""Supplement table: information of the goal region about touch, posture and movement type, given the visual group (several numbers of groups) or the object."""
import glob, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from config import AN, LAST, OUT, SEEDS, SWEEP
from ent_stats import BASE, H, cmi, shuffle_within, types

KS = (3, 6, 9, 14, 20)
vis = lambda w, k: KMeans(k, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w.T))


def objects(d):
    return np.unique([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], np.round(d["rot0"] / (np.pi / 8)))], return_inverse=True)[1]


def job(a):
    s, e = a
    zs = [np.load(f) for f in sorted(glob.glob(str(AN / f"emp/mind2/out2/emp2_{s}_{e:06d}_*.npz")))]
    q = np.argsort(np.concatenate([z["idx"] for z in zs]))
    cat = lambda k, ax: np.concatenate([z[k] for z in zs], axis=ax)
    w = np.load(SWEEP / f"parasite_{s}/simulations/parasite_{s}/storage/{e:06d}/weights.npy", allow_pickle=True)[0]
    reg = KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T)
    V = {f"C{k}": vis(w["visual"], k) for k in KS}
    n, p, P = cat("node0", 0)[q], cat("p_free", 0)[q].astype(float), cat("P", 1)[:, q].astype(float)
    km = KMeans(8, n_init=10, random_state=0).fit(np.concatenate([p, P.reshape(-1, 5)]))
    X = dict(touch=cat("e_free", 0)[q].astype(int), posture=km.predict(p))
    d = np.load(BASE / "rec_gray" / f"{s}_{e:06d}_{120 if e < 250 else 40}.npz")
    o40 = objects(np.load(BASE / "rec_gray" / f"{s}_{LAST:06d}_40.npz"))
    rng, g, out = np.random.default_rng(s), reg[n], []
    given = {k: v[n] for k, v in V.items()} | {"O": o40}
    for nm, c in given.items():
        for ef, x in X.items():
            out.append(dict(seed=s, epoch=e, given=nm, effect=ef, I=cmi(x, g, c), I0=np.mean([cmi(x, shuffle_within(g, c, rng), c) for _ in range(50)]), HG=H(g, c) - H(c)))
    idx = np.where(d["own_t"] >= 0)[0]
    if len(idx) >= 100:
        m, j = d["node"], d["joints"].astype(float)
        C, G = {k: v[m] for k, v in V.items()} | {"O": objects(d)}, reg[m]
        acc = {k: [] for k in C}
        for _ in range(100 if e >= 250 else 60):
            u = rng.choice(idx, 100, replace=False)
            T = types(j[u], 5)
            for k, c in C.items():
                acc[k].append((cmi(T, G[u], c[u]), cmi(T, shuffle_within(G[u], c[u], rng), c[u])))
        out += [dict(seed=s, epoch=e, given=k, effect="type", I=np.mean(v, 0)[0], I0=np.mean(v, 0)[1]) for k, v in acc.items()]
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 10))) as p:
        R = pd.DataFrame(sum(p.map(job, [(s, e) for e in (50, 250, LAST) for s in SEEDS]), []))
    R.to_csv(OUT / "tables/groups_table.csv", index=False, float_format="%.5f")
