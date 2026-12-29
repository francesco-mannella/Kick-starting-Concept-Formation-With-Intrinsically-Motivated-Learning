"""I(C;E), I(G;E) and I(O;E) during the first goal, with E = region of the trained active agent's touch map at the first contact (map_first, Fig 7), its variants, or kind of contact (kind)."""
import os, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from config import SWEEP, AN, OUT, SEEDS
from ent_stats import H
EARLY = Path(os.environ["EARLY_RUNS"]); EPOCHS = (10, 20, 30, 40, 50, 100, 250, 500, 1000, 1499)
mi = lambda x, y: H(x) + H(y) - H(x, y)
km = lambda X: KMeans(9, n_init=50, random_state=0).fit(X)


def at(z, which):
    """touch at the first contact, or at the last step with contact, of each episode; zeros if none"""
    out = np.zeros((len(z["length"]), 40)); k = np.r_[0, np.cumsum(z["length"])]
    for i in range(len(out)):
        t = z["touch"][k[i]:k[i + 1]]; s = np.where(t.sum(1) > 0)[0]
        if len(s):
            out[i] = t[s[0] if which == "first" else s[-1]]
    return out


def one(a):
    s, ep = a
    z = {w: np.load(AN / f"emp/first_goal_{d}/touch_{s}_{ep:06d}.npz") for w, d in (("agent", "agent"), ("parasite", "par"))}
    store = lambda root: root / f"parasite_{s}/simulations/parasite_{s}/storage"; st = store(EARLY if ep < 50 else SWEEP)
    W = {w: np.load(st / f"{ep:06d}" / n, allow_pickle=True)[0] for w, n in (("agent", "weights.npy"), ("parasite", "weights-parasite.npy"))}
    M = np.load(store(SWEEP) / "001499/weights.npy", allow_pickle=True)[0]["ssensory"].T; region = km(M).labels_
    M0 = W["agent"]["ssensory"].T; region0 = km(M0).labels_; rows = []
    E = {w: {"kind": z[w]["e"].astype(int)} for w in z}
    for which in ("first", "last"):
        X = {w: at(z[w], which) for w in z}; hit = {w: X[w].sum(1) > 0 for w in z}
        P = np.concatenate([X[w][hit[w]] for w in z]); raw = km(P) if len(np.unique(P, axis=0)) >= 9 else None
        for w in z:
            node = ((X[w][:, None] - M[None]) ** 2).sum(2).argmin(1)
            E[w][f"map_{which}"] = np.where(hit[w], region[node], 9)
            node0 = ((X[w][:, None] - M0[None]) ** 2).sum(2).argmin(1)
            E[w][f"mapnow_{which}"] = np.where(hit[w], region0[node0], 9)
            if raw is not None:
                g = np.full(len(X[w]), 9)
                if hit[w].any(): g[hit[w]] = raw.predict(X[w][hit[w]])
                E[w][f"raw_{which}"] = g
    for w in z:
        n = z[w]["node0"]; rng = np.random.default_rng(s); pm = [rng.permutation(len(n)) for _ in range(50)]
        X = {"C": km(PCA(10, random_state=0).fit_transform(W[w]["visual"].T)).labels_[n], "G": km(W[w]["policy"].T).labels_[n],
             "O": np.unique(np.stack([z[w]["ctx"], z[w]["rot0"].round(3)], 1), axis=0, return_inverse=True)[1].ravel()}
        for e, v in E[w].items():
            r = dict(seed=s, epoch=ep, who=w, E=e, HE=H(v), none=float((z[w]["e"] == 0).mean()))
            for k, y in X.items():
                r[k] = mi(v, y); r[k + "0"] = np.mean([mi(v, y[q]) for q in pm])
            rows.append(r)
    return rows


jobs = [(s, e) for e in EPOCHS for s in SEEDS]
with ProcessPoolExecutor(int(os.environ.get("NPROC", 10))) as p:
    d = pd.DataFrame(sum(p.map(one, jobs), []))
d.to_csv(OUT / "emp/touch_E_epochs.csv", index=False, float_format="%.5f")
print(d.groupby(["epoch", "E"]).seed.nunique().unstack().to_string())
for k in "CG": d["x" + k] = d[k] - d[k + "0"]
print(d.groupby(["E", "who", "epoch"])[["none", "HE", "C", "C0", "G", "G0"]].mean().round(3).to_string())
