import pickle
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
from scipy.stats import wilcoxon

POL = pickle.load(open("gsplit/w/policy.pkl", "rb"))
E, N, NSUB = 1499, 100, 60
LAB = {}
for line in open("/tmp/claude-1000/s/218595809586/scratchpad/visproto_labels.txt"):
    s, k, v = line.split()
    assert len(v) == 100
    LAB[(int(s), int(k))] = np.array(list(map(int, v)))


def H(a):
    p = np.bincount(np.unique(a, return_inverse=True)[1]).astype(float)
    p /= p.sum()
    return -(p * np.log2(p)).sum()


def MI(T, X):
    return H(T) + H(X) - H(T * 1000 + np.unique(X, return_inverse=True)[1])


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    d = np.load(f"types_ep/g/agent_{seed}_{E:06d}.npz"); a = np.load(f"types_ep/a/aff_{seed}.npz")
    j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
    idx = np.where(np.load(f"types_ep/ev/agent_{seed}_{E:06d}.npz")["own_t"] >= 0)[0]
    node = a["node"].astype(int)
    lab = {"size": np.unique(d["ctx"], return_inverse=True)[1], "rotation": np.unique(np.round(d["rot0"], 3), return_inverse=True)[1],
           "object": np.unique([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])], return_inverse=True)[1],
           "goal6": KMeans(6, n_init=50, random_state=0).fit_predict(POL[("late", seed, E)].T)[node]}
    for k in (3, 6, 9):
        lab[f"vproto{k}"] = LAB[(seed, k)][node]
    acc = {k: [] for k in lab}; nul = {k: [] for k in lab}
    for _ in range(NSUB):
        s = rng.choice(idx, N, replace=False)
        x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
        T = KMeans(8, n_init=5, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
        for k, v in lab.items():
            acc[k].append(MI(T, v[s])); nul[k].append(MI(T, rng.permutation(v[s])))
    r = dict(seed=seed)
    for k in lab:
        r["I_" + k] = np.mean(acc[k]); r["N_" + k] = np.mean(nul[k]); r["H_" + k] = H(lab[k][idx])
    for k in ("size", "rotation", "object"):
        for v in (3, 6, 9):
            r[f"ARI_{k}_p{v}"] = ari(lab[k], lab[f"vproto{v}"])
    rows.append(r)
df = pd.DataFrame(rows)
print("label            H(label)  I(T;label)  null   above   above/H   replications above, p")
for k in ("size", "rotation", "object", "goal6", "vproto3", "vproto6", "vproto9"):
    dd = df["I_" + k] - df["N_" + k]
    print(f"{k:10s} {df['H_'+k].mean():8.2f} {df['I_'+k].mean():10.2f} {df['N_'+k].mean():6.2f} {dd.mean():7.2f} {(dd/df['H_'+k]).mean():7.2f}   {(dd>0).sum()}/10 p {wilcoxon(dd).pvalue:.3f}")
print(df[[c for c in df if c.startswith("ARI")]].mean().round(2).to_string())
