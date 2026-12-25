from config import SEEDS, LAST
from config import STUDY, SWEEP, AN, OUT
import sys, glob
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from emp_an import analyse

R = str(SWEEP)
src, epoch = sys.argv[1], int(sys.argv[2])
seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else SEEDS


def weights(seed, e):
    return np.load(f"{R}/parasite_{seed}/simulations/parasite_{seed}/storage/{e:06d}/weights.npy", allow_pickle=True)[0]


def groups(w):
    return (KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T),
            KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w["visual"].T)))


rows = []
for seed in seeds:
    fs = sorted(glob.glob(f"{src}/emp2_{seed}_{epoch:06d}_*.npz"))
    if len(fs) != 4:
        print("seed", seed, "epoch", epoch, "chunks", len(fs), "skipped", flush=True)
        continue
    zs = [np.load(f) for f in fs]
    o = np.argsort(np.concatenate([z["idx"] for z in zs]))
    cat = lambda k, ax: np.concatenate([z[k] for z in zs], axis=ax)
    G, O = groups(weights(seed, epoch))
    O_fixed = groups(weights(seed, LAST))[1]
    base = dict(node0=cat("node0", 0)[o], nodes=np.arange(100), e_free=cat("e_free", 0)[o], p_free=cat("p_free", 0)[o].astype(float),
                E=cat("E", 1)[:, o].astype(int), P=cat("P", 1)[:, o].astype(float))
    for mode, Og in (("relearned", O), (f"fixed{LAST}", O_fixed)):
        for name, r in analyse(dict(G=G, O=Og, **base)).items():
            rows.append(dict(seed=seed, epoch=epoch, mode=mode, effect=name, **r))
    print("seed", seed, "epoch", epoch, "done", flush=True)
pd.DataFrame(rows).to_csv(f"emp3_{epoch}.csv", index=False, float_format="%.4f")
