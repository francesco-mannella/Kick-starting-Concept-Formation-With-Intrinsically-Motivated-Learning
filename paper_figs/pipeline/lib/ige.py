import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from config import SWEEP, AN, OUT, SEEDS, upto
from ent_stats import H

EARLY = Path(os.environ["EARLY_RUNS"]); EPOCHS = upto(10, 20, 30, 40, 50, 100, 250, 500, 1000)
mi = lambda x, *c: H(x) + H(*c) - H(x, *c)


def agent(s, e):
    if e < 50:
        f = np.load(AN / f"emp/free_agent/free_{s}_{e:06d}.npz"); return f["node0"], f["e_free"].astype(int), f["p_free"].astype(float)
    zs = [np.load(f) for f in sorted((AN / "emp/mind2/out2").glob(f"emp2_{s}_{e:06d}_*.npz"))]; q = np.argsort(np.concatenate([z["idx"] for z in zs])); c = lambda k: np.concatenate([z[k] for z in zs])[q]
    return c("node0"), c("e_free").astype(int), c("p_free").astype(float)


def par(s, e):
    f = np.load(AN / f"emp/free_par/free_{s}_{e:06d}.npz")
    return f["node0"], f["e_free"].astype(int), f["p_free"].astype(float)


def job(a):
    s, e = a; root = EARLY if e < 50 else SWEEP; st = Path(root) / f"parasite_{s}/simulations/parasite_{s}/storage/{e:06d}"; A, B = agent(s, e), par(s, e); out = []
    for who, (n, x, p), wf in (("agent", A, "weights.npy"), ("parasite", B, "weights-parasite.npy")):
        w = np.load(st / wf, allow_pickle=True)[0]; V = PCA(10, random_state=0).fit_transform(w["visual"].T); rng = np.random.default_rng(s * 10000 + e); pm = [rng.permutation(len(n)) for _ in range(50)]; r = dict(who=who, seed=s, epoch=e, HE=H(x))
        for nm, X, ks in (("C", V, (6, 9)), ("G", w["policy"].T, (6, 9))):
            for k in ks:
                y = KMeans(k, n_init=50, random_state=0).fit_predict(X)[n]; r[f"{nm}{k}"] = mi(x, y); r[f"{nm}{k}0"] = np.mean([mi(x, y[q]) for q in pm]); r[f"H{nm}{k}"] = H(y)
        out.append(r)
    return out


with ProcessPoolExecutor(int(os.environ.get("NPROC", 10))) as p:
    R = pd.DataFrame(sum(p.map(job, [(s, e) for s in SEEDS for e in EPOCHS]), []))
R.to_csv(OUT / "emp/touch_CG.csv", index=False, float_format="%.5f")
