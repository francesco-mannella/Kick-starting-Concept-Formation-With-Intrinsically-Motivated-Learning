import sys, glob
import numpy as np, pandas as pd
from sklearn.cluster import KMeans


def code(*a):
    c = np.zeros(len(a[0]), dtype=np.int64)
    for x in a:
        c = c * 1000 + np.unique(x, return_inverse=True)[1]
    return c


def H(*a):
    p = np.bincount(np.unique(code(*a), return_inverse=True)[1]).astype(float)
    p /= p.sum()
    return -(p * np.log2(p)).sum()


def mi(E, G, O):
    return H(E, O) + H(G, O) - H(E, G, O) - H(O)


def capacity(counts, iters=300):
    P = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    ok = counts.sum(1) > 0
    P = P[ok]
    p = np.full(len(P), 1 / len(P))
    for _ in range(iters):
        q = p @ P
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(P > 0, P * np.log2(P / q), 0).sum(1)
        p = p * 2 ** d
        p /= p.sum()
    q = p @ P
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(P > 0, P * np.log2(P / q), 0).sum(1)
    uni = np.full(len(P), 1 / len(P))
    qu = uni @ P
    with np.errstate(divide="ignore", invalid="ignore"):
        du = np.where(P > 0, P * np.log2(P / qu), 0).sum(1)
    return float((p * d).sum()), float((uni * du).sum())


def analyse(f, nshuf=50, seed=0):
    rng = np.random.default_rng(seed)
    z = np.load(f) if isinstance(f, str) else f
    G, Ogrp, node0, nodes = z["G"], z["O"], z["node0"], z["nodes"]
    n = len(node0)
    O = Ogrp[node0]
    Gf = G[node0]
    gn = G[nodes]
    allp = np.concatenate([z["p_free"], z["P"].reshape(-1, 5)])
    km = KMeans(8, n_init=10, random_state=0).fit(allp)
    res = {}
    for name, Ef, Ef_forced in (("touch", z["e_free"], z["E"]), ("posture", km.predict(z["p_free"]), km.predict(z["P"].reshape(-1, 5)).reshape(z["P"].shape[:2]))):
        eff = mi(Ef, Gf, O)
        null = []
        for _ in range(nshuf):
            sh = Gf.copy()
            for v in np.unique(O):
                m = np.where(O == v)[0]
                sh[m] = Gf[rng.permutation(m)]
            null.append(mi(Ef, sh, O))
        pot, uni, pot_n, uni_n = 0.0, 0.0, 0.0, 0.0
        for v in np.unique(O):
            idx = np.where(O == v)[0]
            wt = len(idx) / n
            ev = Ef_forced[:, idx]
            k = int(Ef_forced.max()) + 1
            def counts(labels, ev=ev):
                cnt = np.zeros((6, k))
                for g in range(6):
                    cnt[g] = np.bincount(ev[labels == g].ravel(), minlength=k)
                return cnt
            a, b = capacity(counts(gn))
            pot += wt * a; uni += wt * b
            nn = [capacity(counts(gn, np.take_along_axis(ev, rng.permutation(ev.shape[0])[:, None] * 0 + np.argsort(rng.random(ev.shape), axis=0), axis=0))) for _ in range(10)]
            pot_n += wt * np.mean([x[0] for x in nn]); uni_n += wt * np.mean([x[1] for x in nn])
        res[name] = dict(H_E_O=H(Ef, O) - H(O), eff=eff, eff_null=float(np.mean(null)), pot=pot, pot_null=pot_n, uni=uni, uni_null=uni_n)
    return res


if __name__ == "__main__":
    for f in sorted(glob.glob(sys.argv[1])):
        r = analyse(f)
        print(f.split("/")[-1])
        for k, v in r.items():
            print("  ", k, {a: round(b, 3) for a, b in v.items()})
