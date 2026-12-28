from config import SEEDS, LAST
from config import STUDY, SWEEP, AN, OUT
from multiprocessing import Pool
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score as nmi, silhouette_score

R = SWEEP


def H(*v):
    p = np.unique(np.stack(v, 1), axis=0, return_counts=True)[1] / len(v[0])
    return float(-(p * np.log2(p)).sum())


def pattern(a):
    x, y, z = a
    if x == y == z:
        return "AAA"
    return "AAB" if x == y else "ABA" if x == z else "ABB" if y == z else "ABC"


def one(seed):
    rng = np.random.default_rng(seed)
    w = np.load(R / f"parasite_{seed}/simulations/parasite_{seed}/storage/{LAST:06d}/weights.npy", allow_pickle=True)[0]
    G = KMeans(6, n_init=50, random_state=0).fit_predict(w["policy"].T)
    C = KMeans(9, n_init=50, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(w["visual"].T))
    side = int(round(len(G) ** 0.5))
    tr = pd.read_pickle(f"tr_{seed}.pkl")
    ds = pd.read_pickle(f"ds_{seed}.pkl")
    obj = pd.factorize(pd.Series(list(zip(ds.context, ds.rot0))))[0]
    seqs, durs = [], []
    for ep, g in tr.groupby("episode_id", sort=True):
        gg = g.groupby("goal_id", sort=True)
        first = gg[["prototype_x", "prototype_y"]].first().values
        seqs.append(np.round(first).astype(int) @ [side, 1])
        durs.append(gg.size().values)
    assert len(seqs) == len(obj) == 360
    n = np.array([len(s) for s in seqs])
    out = {"seed": seed, "n_objects": int(obj.max() + 1), "n1": int((n == 1).sum()), "n2": int((n == 2).sum()), "n3": int((n == 3).sum()), "n4": int((n >= 4).sum()),
           "mean_goals": float(n.mean()), "max_goals": int(n.max()), "dur_done": float(np.median(np.concatenate([d[:-1] for d in durs])))}

    k = np.concatenate([np.arange(len(s) - 1) for s in seqs])
    o = np.concatenate([np.full(len(s) - 1, obj[i]) for i, s in enumerate(seqs)])
    a = np.concatenate([s[:-1] for s in seqs])
    b = np.concatenate([s[1:] for s in seqs])
    out["transitions"] = len(a)
    cells = pd.DataFrame({"o": o, "k": k}).groupby(["o", "k"]).indices.values()
    def shuffled_next():
        bb = b.copy()
        for i in cells:
            bb[i] = b[rng.permutation(i)]
        return bb
    nulls = [shuffled_next() for _ in range(100)]
    for name, lab in (("node", np.arange(len(G))), ("C", C), ("G", G)):
        out[f"same_{name}"] = float((lab[a] == lab[b]).mean())
        out[f"same_{name}_null"] = float(np.mean([(lab[a] == lab[bb]).mean() for bb in nulls]))
    out["H_Cnext"] = H(C[b], C[a]) - H(C[a])
    out["H_Cnext_null"] = float(np.mean([H(C[bb], C[a]) - H(C[a]) for bb in nulls]))
    I = lambda prev, nxt, c: H(prev, c) + H(nxt, c) - H(prev, nxt, c) - H(c)
    out["I_G"] = I(G[a], G[b], C[b])
    cidx = pd.Series(C[b]).groupby(C[b]).indices.values()
    def perm():
        p = G[a].copy()
        for i in cidx:
            p[i] = p[rng.permutation(i)]
        return p
    out["I_G_null"] = float(np.mean([I(perm(), G[b], C[b]) for _ in range(100)]))

    has3 = np.where(n >= 3)[0]
    N = np.array([seqs[i][:3] for i in has3])
    out["n_three"] = len(N)
    ob3 = obj[has3]
    ocell = pd.Series(ob3).groupby(ob3).indices.values()
    def shuffled_later():
        M = N.copy()
        for col in (1, 2):
            for i in ocell:
                M[i, col] = N[rng.permutation(i), col]
        return M
    later = [shuffled_later() for _ in range(100)]
    for name, lab in (("node", np.arange(len(G))), ("C", C), ("G", G)):
        obs = pd.Series([pattern(r) for r in lab[N]]).value_counts()
        null = pd.concat([pd.Series([pattern(r) for r in lab[M]]).value_counts() for M in later], axis=1).fillna(0).mean(axis=1)
        for p in ("AAA", "AAB", "ABA", "ABB", "ABC"):
            out[f"pat_{name}_{p}"] = float(obs.get(p, 0) / len(N))
            out[f"pat_{name}_{p}_null"] = float(null.get(p, 0) / len(N))

    X = np.stack([N[:, 1] // side, N[:, 1] % side, N[:, 2] // side, N[:, 2] % side], 1).astype(float)
    fits = {q: KMeans(q, n_init=20, random_state=0).fit_predict(X) for q in range(2, 11)}
    q = max(fits, key=lambda q: silhouette_score(X, fits[q]))
    out["k_sil"], out["sil"] = q, float(silhouette_score(X, fits[q]))
    cl = fits[q]
    for name, lab in (("C1", C[N[:, 0]]), ("G1", G[N[:, 0]]), ("obj", ob3)):
        out[f"nmi_{name}"] = float(nmi(lab, cl))
        out[f"nmi_{name}_null"] = float(np.mean([nmi(lab, rng.permutation(cl)) for _ in range(100)]))
    json.dump({"seqs": [s.tolist() for s in seqs], "obj": obj.tolist(), "G": G.tolist(), "C": C.tolist(), "has3": has3.tolist(), "cl": cl.tolist(),
               "dur": [d.tolist() for d in durs]}, open(f"seq_{seed}.json", "w"))
    return out


with Pool(4) as p:
    res = pd.DataFrame(p.map(one, SEEDS))
res.to_csv("seq_stats.csv", index=False)
print(res.T.to_csv(sep=" ", float_format="%.3f"))
