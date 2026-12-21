import pickle
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

POL = pickle.load(open("gsplit/w/policy.pkl", "rb"))
E, N, NSUB = 1499, 100, 100
LAB = {}
for line in open("/tmp/claude-1000/s/218595809586/scratchpad/visproto_labels.txt"):
    s, k, v = line.split(); LAB[(int(s), int(k))] = np.array(list(map(int, v)))


def code(*a):
    c = np.zeros(len(a[0]), dtype=np.int64)
    for x in a:
        c = c * 1000 + np.unique(x, return_inverse=True)[1]
    return c


def H(*a):
    p = np.bincount(np.unique(code(*a), return_inverse=True)[1]).astype(float)
    p /= p.sum()
    return -(p * np.log2(p)).sum()


def parts(T, V, G):
    return dict(H_V=H(V), H_T_V=H(T, V) - H(V), H_G_V=H(G, V) - H(V), I_TG_V=H(T, V) + H(G, V) - H(T, G, V) - H(V),
                H_T_GV=H(T, G, V) - H(G, V), I_TV=H(T) + H(V) - H(T, V), I_TG=H(T) + H(G) - H(T, G))


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    d = np.load(f"types_ep/g/agent_{seed}_{E:06d}.npz"); a = np.load(f"types_ep/a/aff_{seed}.npz")
    j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
    idx = np.where(np.load(f"types_ep/ev/agent_{seed}_{E:06d}.npz")["own_t"] >= 0)[0]
    node = a["node"].astype(int)
    G = KMeans(6, n_init=50, random_state=0).fit_predict(POL[("late", seed, E)].T)[node]
    obj = np.unique([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])], return_inverse=True)[1]
    cond = {"vis9": LAB[(seed, 9)][node]}
    acc = {k: [] for k in cond}
    for _ in range(NSUB):
        s = rng.choice(idx, N, replace=False)
        x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
        T = KMeans(8, n_init=5, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
        for k, V in cond.items():
            r = parts(T, V[s], G[s])
            sh = G[s].copy()
            for v in np.unique(V[s]):
                m = np.where(V[s] == v)[0]; sh[m] = G[s][rng.permutation(m)]
            r["I_null"] = parts(T, V[s], sh)["I_TG_V"]
            r["H_T"] = H(T); r["H_G"] = H(G[s])
            acc[k].append(r)
    for k in cond:
        rows.append(dict(seed=seed, cond=k, **pd.DataFrame(acc[k]).mean().to_dict()))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
c = ["H_V", "H_G", "H_T", "H_G_V", "H_T_V", "I_TG_V", "I_null", "H_T_GV", "I_TV", "I_TG"]
print(df.groupby("cond")[c].mean().round(2).T.to_string())
for k in ("vis9",):
    q = df[df.cond == k]; dd = q.I_TG_V - q.I_null
    print(k, "I(T;G|V)-null %.2f, above %d/10, p %.3f; sum check max|H(T|V)-I-H(T|G,V)| %.3f" % (dd.mean(), (dd > 0).sum(), wilcoxon(dd).pvalue, (q.H_T_V - q.I_TG_V - q.H_T_GV).abs().max()))
