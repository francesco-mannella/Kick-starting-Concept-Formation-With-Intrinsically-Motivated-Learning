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


def split(T, O, G):
    return dict(H_G_O=H(G, O) - H(O), I=H(T, O) + H(G, O) - H(T, G, O) - H(O), H_T_GO=H(T, G, O) - H(G, O))


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    d = np.load(f"types_ep/g/agent_{seed}_{E:06d}.npz"); a = np.load(f"types_ep/a/aff_{seed}.npz")
    j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
    idx = np.where(np.load(f"types_ep/ev/agent_{seed}_{E:06d}.npz")["own_t"] >= 0)[0]
    node = a["node"].astype(int)
    O_all = LAB[(seed, 9)][node]
    G_all = KMeans(6, n_init=50, random_state=0).fit_predict(POL[("late", seed, E)].T)[node]
    acc = []
    for _ in range(NSUB):
        s = rng.choice(idx, N, replace=False)
        x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
        T = KMeans(8, n_init=10, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
        O, G = O_all[s], G_all[s]
        r = dict(H_O=H(O), H_T=H(T), H_O_T=H(T, O) - H(T), H_T_O=H(T, O) - H(O))
        Os = rng.permutation(O)
        r["null_O_T"], r["null_T_O"] = H(T, Os) - H(T), H(T, Os) - H(Os)
        r.update(split(T, O, G))
        sh = G.copy()
        for v in np.unique(O):
            m = np.where(O == v)[0]; sh[m] = G[rng.permutation(m)]
        r["I_null"] = split(T, O, sh)["I"]
        acc.append(r)
    rows.append(dict(seed=seed, **pd.DataFrame(acc).mean().to_dict()))
df = pd.DataFrame(rows)
df.to_csv("/tmp/claude-1000/s/218595809586/scratchpad/fig7_final.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(df.drop(columns="seed").agg(["mean", "std"]).round(2).T.to_string())
dd = df.I - df.I_null
print("I - null %.2f, above %d/10, p %.3f" % (dd.mean(), (dd > 0).sum(), wilcoxon(dd).pvalue))
print("fraction of H(T|O) removed by G: %.2f ; above chance %.2f" % ((df.I / df.H_T_O).mean(), (dd / df.H_T_O).mean()))
