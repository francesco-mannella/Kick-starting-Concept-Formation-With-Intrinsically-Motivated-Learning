import os
from config import SEEDS
from config import STUDY, SWEEP, AN, OUT
from multiprocessing import Pool
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi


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
    d = json.load(open(f"seq_{seed}.json"))
    C, G, obj = np.array(d["C"]), np.array(d["G"]), np.array(d["obj"])
    seqs, rep_d, new_d = [], [], []
    for s, dur in zip(d["seqs"], d["dur"]):
        seqs.append([n for i, n in enumerate(s) if i == 0 or n != s[i - 1]])
        for i in range(1, len(s) - 1):
            (rep_d if s[i] == s[i - 1] else new_d).append(dur[i])
    n = np.array([len(s) for s in seqs])
    out = {"seed": seed, "m1": int((n == 1).sum()), "m2": int((n == 2).sum()), "m3": int((n == 3).sum()), "m4": int((n >= 4).sum()), "mean_distinct": float(n.mean()),
           "dur_repeat": float(np.median(rep_d)), "dur_new": float(np.median(new_d)), "n_repeat": len(rep_d), "n_new": len(new_d)}
    pool = {}
    for i, s in enumerate(seqs):
        for k, node in enumerate(s):
            pool.setdefault((obj[i], k), []).append(node)
    pool = {key: np.array(v) for key, v in pool.items()}

    def draw(o, k, prev, keep):
        c = pool[(o, k)]
        c = c[c != prev]
        return rng.choice(c) if len(c) else keep

    a = np.array([x for s in seqs for x in s[:-1]])
    b = np.array([x for s in seqs for x in s[1:]])
    meta = [(obj[i], k + 1) for i, s in enumerate(seqs) for k in range(len(s) - 1)]
    nulls = [np.array([draw(o, k, p, q) for (o, k), p, q in zip(meta, a, b)]) for _ in range(50)]
    out["H_Cnext"] = H(C[b], C[a]) - H(C[a])
    out["H_Cnext_null"] = float(np.mean([H(C[bb], C[a]) - H(C[a]) for bb in nulls]))
    I = lambda prev, nxt, c: H(prev, c) + H(nxt, c) - H(prev, nxt, c) - H(c)
    out["I_G"] = I(G[a], G[b], C[b])
    cells = pd.Series(C[b]).groupby(C[b]).indices.values()

    def perm():
        p = G[a].copy()
        for i in cells:
            p[i] = p[rng.permutation(i)]
        return p
    out["I_G_null"] = float(np.mean([I(perm(), G[b], C[b]) for _ in range(100)]))

    has3 = np.where(n >= 3)[0]
    N = np.array([seqs[i][:3] for i in has3])
    out["n_three"] = len(N)
    later = []
    for _ in range(50):
        M = N.copy()
        for r, i in enumerate(has3):
            M[r, 1] = draw(obj[i], 1, M[r, 0], N[r, 1])
            M[r, 2] = draw(obj[i], 2, M[r, 1], N[r, 2])
        later.append(M)
    for name, lab in (("node", np.arange(100)), ("C", C), ("G", G)):
        obs = pd.Series([pattern(r) for r in lab[N]]).value_counts()
        null = pd.concat([pd.Series([pattern(r) for r in lab[M]]).value_counts() for M in later], axis=1).fillna(0).mean(axis=1)
        for p in ("AAA", "AAB", "ABA", "ABB", "ABC"):
            out[f"pat_{name}_{p}"] = float(obs.get(p, 0) / len(N))
            out[f"pat_{name}_{p}_null"] = float(null.get(p, 0) / len(N))
    X = np.stack([N[:, 1] // 10, N[:, 1] % 10, N[:, 2] // 10, N[:, 2] % 10], 1).astype(float)
    # nine clusters need nine distinct chains
    enough = len(np.unique(X, axis=0)) >= 9
    cl = KMeans(9, n_init=20, random_state=0).fit_predict(X) if enough else np.zeros(len(X), int)
    for name, lab in (("C1", C[N[:, 0]]), ("G1", G[N[:, 0]]), ("obj", obj[has3])):
        if not enough:
            out[f"nmi_{name}"] = out[f"nmi_{name}_null"] = np.nan
            continue
        out[f"nmi_{name}"] = float(nmi(lab, cl))
        out[f"nmi_{name}_null"] = float(np.mean([nmi(lab, rng.permutation(cl)) for _ in range(100)]))
    if seed == int(os.environ["DEMO_SEED"]):
        json.dump({"seqs": N.tolist(), "cl": cl.tolist()}, open(f"clusters_{seed}.json", "w"), separators=(",", ":"))
    return out


with Pool(4) as p:
    pd.DataFrame(p.map(one, SEEDS)).to_csv("seq_stats2.csv", index=False)
