import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from emp_an import H, mi
K = Path.home() / "tmp/kss/ln"
for cond, src, sweep in (("binary", Path("bin"), "knorm2sigma3inv001gfb"), ("gray", K / "gray/emp/out2", "knorm2sigma3inv001gfbgray")):
    rows = []
    for s in range(100, 110):
        zs = [np.load(f) for f in sorted(glob.glob(f"{src}/emp2_{s}_001499_*.npz"))]
        if len(zs) != 4: continue
        o = np.argsort(np.concatenate([z["idx"] for z in zs]))
        n0 = np.concatenate([z["node0"] for z in zs])[o]
        e = np.concatenate([z["e_free"] for z in zs])[o]
        w = np.load(f"{K}/yoked/{sweep}/parasite_{s}/simulations/parasite_{s}/storage/001499/weights.npy", allow_pickle=True)[0]
        G = KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T)[n0]
        C = KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w["visual"].T))[n0]
        rows.append(dict(seed=s, H_E_C=H(e, C) - H(C), H_G_C=H(G, C) - H(C), I=mi(e, G, C), H_G=H(G)))
    d = pd.DataFrame(rows)
    print(cond); print(d.round(2).to_string(index=False)); print(d.drop(columns="seed").agg(["mean", "median"]).round(3).to_string())
