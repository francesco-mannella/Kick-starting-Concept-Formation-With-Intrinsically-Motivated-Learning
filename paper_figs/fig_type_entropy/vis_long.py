import pickle
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

POL = pickle.load(open("gsplit/w/policy.pkl", "rb"))
VIS = np.load("/tmp/claude-1000/s/218595809586/scratchpad/vis3_epochs.npy", allow_pickle=True).item()
EARLY, LATE, N, NSUB = (0, 10, 20, 30, 40, 50, 100), (250, 500, 1000, 1499), 100, 60


def load(seed, epoch):
    if epoch in LATE:
        d = np.load(f"types_ep/g/agent_{seed}_{epoch:06d}.npz")
        a = np.load(f"types_ep/a/aff_{seed}.npz")
        j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
        own = np.load(f"types_ep/ev/agent_{seed}_{epoch:06d}.npz")["own_t"]
        node = np.round(d["goal_xy"].reshape(360, 149, 2)[:, 0].astype(float)).astype(int) @ [10, 1]
    else:
        d = np.load(f"early/ev/agent_{seed}_{epoch:06d}.npz")
        g = np.load(f"gsplit/goal/agent_{seed}_{epoch:06d}.npz")
        j, own, node = d["joints"].astype(float), d["own_t"], g["node"]
    return j, np.where(own >= 0)[0], node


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


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    for epoch in EARLY + LATE:
        j, idx, node = load(seed, epoch)
        if len(idx) < N:
            continue
        G = KMeans(6, n_init=50, random_state=0).fit_predict(POL[("late" if epoch in LATE else "early", seed, epoch)].T)[node]
        O = VIS[(seed, epoch)][node]
        acc = []
        for _ in range(NSUB):
            s = rng.choice(idx, N, replace=False)
            x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
            T = KMeans(8, n_init=5, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
            r = parts(T, O[s], G[s])
            sh = G[s].copy()
            for v in np.unique(O[s]):
                m = np.where(O[s] == v)[0]; sh[m] = G[s][rng.permutation(m)]
            r["I_null"] = parts(T, O[s], sh)["I"]
            acc.append(r)
        rows.append(dict(seed=seed, epoch=epoch, n_event=len(idx), **pd.DataFrame(acc).mean().to_dict()))
df = pd.DataFrame(rows)
df.to_csv("/tmp/claude-1000/s/218595809586/scratchpad/vis_long.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
df["I_above"] = df.I - df.I_null
c = ["H_O", "H_G_O", "H_T_O", "I", "I_null", "I_above", "H_T_GO"]
g = df.groupby("epoch")
print(g[c].mean().round(2).to_string()); print("replications per epoch", g.seed.count().to_dict())
print("sd"); print(g[["H_T_O", "I", "H_T_GO"]].std().round(2).T.to_string())
for col in ("H_T_O", "I", "I_above", "H_T_GO", "H_O"):
    w = df.pivot(index="seed", columns="epoch", values=col)
    out = []
    for a, b in ((10, 50), (10, 100), (100, 1499), (10, 1499)):
        x = w[[a, b]].dropna(); d = x[b] - x[a]
        out.append(f"{a}->{b}: {x[a].mean():.2f}->{x[b].mean():.2f} ({(d>0).sum()}/{len(d)} up, p {wilcoxon(d).pvalue:.3f})")
    print(col, " | ".join(out))
