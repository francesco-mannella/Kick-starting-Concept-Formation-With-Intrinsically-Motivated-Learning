import numpy as np, pandas as pd, sys
from multiprocessing import Pool
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
R = "/home/fmannella/tmp/kss/ln/early_sweep"
Y = "/home/fmannella/tmp/kss/ln/yoked/knorm2sigma3inv001gfb/parasite_%d/simulations/parasite_%d/storage/%06d/weights.npy"
EPOCHS, N, NSUB = (50, 100, 150, 200, 250), 100, 60

def code(*a):
    c = np.zeros(len(a[0]), dtype=np.int64)
    for x in a:
        c = c * 1000 + np.unique(x, return_inverse=True)[1]
    return c

def H(*a):
    p = np.bincount(np.unique(code(*a), return_inverse=True)[1]).astype(float)
    p /= p.sum()
    return -(p * np.log2(p)).sum()

def parts(T, O, G):
    return dict(H_O=H(O), H_G_O=H(G, O) - H(O), H_T_O=H(T, O) - H(O), I=H(T, O) + H(G, O) - H(T, G, O) - H(O), H_T_GO=H(T, G, O) - H(G, O))

def job(seed):
    rng = np.random.default_rng(seed)
    out = []
    for e in EPOCHS:
        w = np.load(Y % (seed, seed, e), allow_pickle=True)[0]
        d = np.load(f"{R}/eval/agent_{seed}_{e:06d}.npz"); g = np.load(f"{R}/goal/agent_{seed}_{e:06d}.npz")
        j, own, node = d["joints"].astype(float), d["own_t"], g["node"].astype(int)
        idx = np.where(own >= 0)[0]
        if len(idx) < N:
            continue
        Z = PCA(10, random_state=0).fit_transform(w["visual"].T)
        G = KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T)[node]
        w15 = np.load(Y % (seed, seed, 1499), allow_pickle=True)[0]; lab15 = KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w15["visual"].T)); phys = np.unique(np.char.add(d["ctx"].astype(str), np.round(d["rot0"], 3).astype(str)), return_inverse=True)[1]; Os = {"phys": phys, "fix": lab15[node]}
        acc = {k: [] for k in Os}
        for _ in range(NSUB):
            s = rng.choice(idx, N, replace=False)
            x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
            T = KMeans(8, n_init=5, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
            for k, O in Os.items():
                r = parts(T, O[s], G[s])
                sh = G[s].copy()
                for v in np.unique(O[s]):
                    m = np.where(O[s] == v)[0]; sh[m] = G[s][rng.permutation(m)]
                r["I_null"] = parts(T, O[s], sh)["I"]
                acc[k].append(r)
        for k in Os:
            out.append(dict(seed=seed, epoch=e, k=k, n_event=len(idx), **pd.DataFrame(acc[k]).mean().to_dict()))
    return out

if __name__ == "__main__":
    with Pool(5) as p:
        rows = [r for o in p.map(job, range(100, 110)) for r in o]
    pd.DataFrame(rows).to_csv(R + "/long_ctrl.csv", index=False, float_format="%.4f")
    print("LONG DONE")
