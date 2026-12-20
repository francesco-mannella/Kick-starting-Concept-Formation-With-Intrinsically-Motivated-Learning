import pickle, sys
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"
POL = pickle.load(open("gsplit/w/policy.pkl", "rb"))
EARLY, LATE, N, NSUB = (0, 10, 20, 30, 40, 50, 100), (250, 500, 1000, 1499), 100, 100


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
    h_o, h_g, h_tg = H(O), H(G), H(T, G)
    h_to, h_go, h_tgo = H(T, O), H(G, O), H(T, G, O)
    return dict(H_T_given_O=h_to - h_o, H_G_given_O=h_go - h_o, H_T_given_G=h_tg - h_g,
                I_TG_given_O=h_to + h_go - h_tgo - h_o, H_T_given_GO=h_tgo - h_go)


def load(seed, epoch):
    if epoch in LATE:
        d = np.load(f"types_ep/g/agent_{seed}_{epoch:06d}.npz")
        a = np.load(f"types_ep/a/aff_{seed}.npz")
        j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
        own = np.load(f"types_ep/ev/agent_{seed}_{epoch:06d}.npz")["own_t"]
        node = np.round(d["goal_xy"].reshape(360, 149, 2)[:, 0].astype(float)).astype(int) @ [10, 1]
        ctx, rot = d["ctx"], d["rot0"]
    else:
        d = np.load(f"early/ev/agent_{seed}_{epoch:06d}.npz")
        g = np.load(f"gsplit/goal/agent_{seed}_{epoch:06d}.npz")
        assert np.array_equal(g["own_t"], d["own_t"]), (seed, epoch)
        j, own, ctx, rot, node = d["joints"].astype(float), d["own_t"], d["ctx"], d["rot0"], g["node"]
    return j, np.array([f"{c}_{r:.3f}" for c, r in zip(ctx, rot)]), np.where(own >= 0)[0], node


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    for epoch in EARLY + LATE:
        j, obj, idx, node = load(seed, epoch)
        if len(idx) < N:
            continue
        P = POL[("late" if epoch in LATE else "early", seed, epoch)].T
        grp = KMeans(6, n_init=50, random_state=0).fit_predict(P)
        res = {"node": node, "policy6": grp[node], "grid3": (node // 10) * 3 // 10 * 3 + (node % 10) * 3 // 10}
        acc = {k: [] for k in res}
        nrng = np.random.default_rng(seed * 100 + epoch)
        for _ in range(NSUB):
            s = rng.choice(idx, N, replace=False)
            x = (j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)
            T = KMeans(8, n_init=10, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x.reshape(N, -1)))
            O = obj[s]
            for k, G in res.items():
                g = G[s]
                r = parts(T, O, g)
                shuf = g.copy()
                for o in np.unique(O):
                    m = np.where(O == o)[0]
                    shuf[m] = g[nrng.permutation(m)]
                r["I_null"] = parts(T, O, shuf)["I_TG_given_O"]
                r["n_goals"] = len(np.unique(g))
                acc[k].append(r)
        for k, v in acc.items():
            df = pd.DataFrame(v)
            rows.append(dict(seed=seed, epoch=epoch, resolution=k, n_event=len(idx), **df.mean().to_dict()))
per = pd.DataFrame(rows)
per.to_csv(D + "type_entropies_perceptual_motor.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 220)
cols = ["H_T_given_O", "H_G_given_O", "H_T_given_G", "I_TG_given_O", "H_T_given_GO", "I_null", "n_goals"]
for k in ("node", "policy6", "grid3"):
    p = per[per.resolution == k]
    g = p.groupby("epoch")
    print("==", k, "\nmean\n", g[cols].mean().round(3).T.to_string(), "\nsd\n", g[cols].std().round(3).T.to_string(), "\nseeds", g.n_event.count().to_dict())
    print("sum check max |H(T|O) - I - H(T|GO)|", float((p.H_T_given_O - p.I_TG_given_O - p.H_T_given_GO).abs().max()))
    for e in (50, 100, 1499):
        out = []
        for c in ("H_T_given_O", "I_TG_given_O", "H_T_given_GO"):
            w = p.pivot(index="seed", columns="epoch", values=c)
            ok = w[[0, e]].dropna(); d = ok[e] - ok[0]
            out.append(f"{c} {d.mean():+.3f} ({(d > 0).sum()}/{len(d)} up, p {wilcoxon(d).pvalue:.3f})")
        w = p.pivot(index="seed", columns="epoch", values="H_T_given_O"); ok = w[[0, e]].dropna(); tot = (ok[e] - ok[0]).mean()
        sh = [(p.pivot(index="seed", columns="epoch", values=c)[[0, e]].dropna().pipe(lambda z: (z[e] - z[0]).mean()) / tot) for c in ("I_TG_given_O", "H_T_given_GO")]
        print(k, f"{e} vs 0:", " | ".join(out), f"| share of fall: perceptual {sh[0]:.2f} motor {sh[1]:.2f}")
