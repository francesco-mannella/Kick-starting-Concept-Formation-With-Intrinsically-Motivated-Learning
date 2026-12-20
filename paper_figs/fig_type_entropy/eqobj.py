import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"
NSUB, N = 100, 100


def load(seed, epoch):
    if epoch == 1499:
        d = np.load(f"types_ep/g/agent_{seed}_{epoch:06d}.npz")
        a = np.load(f"types_ep/a/aff_{seed}.npz")
        j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
        own = np.load(f"types_ep/ev/agent_{seed}_{epoch:06d}.npz")["own_t"]
        ctx, rot = d["ctx"], d["rot0"]
    else:
        d = np.load(f"early/ev/agent_{seed}_{epoch:06d}.npz")
        j, own, ctx, rot = d["joints"].astype(float), d["own_t"], d["ctx"], d["rot0"]
    return j, np.array([f"{c}_{r:.3f}" for c, r in zip(ctx, rot)]), np.where(own >= 0)[0]


def hent(lab):
    p = np.bincount(lab, minlength=8) / len(lab)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


rows = []
for seed in range(100, 110):
    for epoch in (0, 10, 20, 50, 100, 1499):
        j, obj, idx = load(seed, epoch)
        r = dict(seed=seed, epoch=epoch, n_event=len(idx))
        if len(idx) >= N:
            rng = np.random.default_rng(seed * 1000 + epoch)
            res = {5: [], 10: []}
            for _ in range(NSUB):
                s = rng.choice(idx, N, replace=False)
                x = ((j[s] - j[s].mean((0, 1))) / np.maximum(j[s].std((0, 1)), 1e-6)).reshape(N, -1)
                lab = KMeans(8, n_init=10, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x))
                for m in res:
                    hs = []
                    for o in np.unique(obj[s]):
                        sel = np.where(obj[s] == o)[0]
                        if len(sel) >= m:
                            hs.append(hent(lab[rng.choice(sel, m, replace=False)]))
                    if hs:
                        res[m].append((np.mean(hs), len(hs)))
            for m, v in res.items():
                v = np.array(v)
                r[f"m{m}_H_T_given_O"] = v[:, 0].mean() if len(v) else np.nan
                r[f"m{m}_eff_types"] = 2 ** r[f"m{m}_H_T_given_O"] if len(v) else np.nan
                r[f"m{m}_objects_used"] = v[:, 1].mean() if len(v) else np.nan
                r[f"m{m}_subsets_valid"] = len(v)
        rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + "type_entropies_equal_per_object.csv", index=False, float_format="%.4f")
g = per.drop(columns="seed").groupby("epoch")
pd.set_option("display.width", 200)
cols = [c for c in per.columns if c.startswith("m")]
print(g.mean()[cols].round(3).T.to_string()); print(g.std()[cols].round(3).T.to_string()); print(g.count()[cols].T.to_string())
for m in (5, 10):
    for c in (f"m{m}_H_T_given_O", f"m{m}_eff_types"):
        w = per.pivot(index="seed", columns="epoch", values=c)
        for e in (10, 20, 50, 100, 1499):
            ok = w[[0, e]].dropna(); dd = ok[e] - ok[0]
            print(c, f"{e}-0 mean {dd.mean():.3f}, higher {(dd > 0).sum()} of {len(dd)}, p {wilcoxon(dd).pvalue:.3f}")
