import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


def fit(j, obj):
    x = ((j - j.mean((0, 1))) / np.maximum(j.std((0, 1)), 1e-6)).reshape(len(j), -1)
    lab = KMeans(8, n_init=10, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x))
    t = pd.crosstab(obj, lab).values.astype(float)
    ht, ho, hj = H(t.sum(0)), H(t.sum(1)), H(t.ravel())
    return ho, ht, hj - ht, hj - ho


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    for epoch in (0, 250, 500, 1000, 1499):
        d = np.load(f"g/agent_{seed}_{epoch:06d}.npz")
        a = np.load(f"a/aff_{seed}.npz")
        j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
        obj = np.array([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])])
        idx = np.where(np.load(f"ev/agent_{seed}_{epoch:06d}.npz")["own_t"] >= 0)[0]
        r = dict(seed=seed, epoch=epoch, n_event=len(idx), low_n=len(idx) < 250)
        if len(idx) >= 30:
            r.update(zip(("all_H_O", "all_H_type", "all_H_O_given_T", "all_H_T_given_O"), fit(j[idx], obj[idx])))
        if len(idx) >= 250:
            v = np.array([fit(j[s], obj[s]) for s in (rng.choice(idx, 250, replace=False) for _ in range(100))])
            r.update(zip(("eq250_H_O", "eq250_H_type", "eq250_H_O_given_T", "eq250_H_T_given_O"), v.mean(0)))
            r["eq250_H_O_given_T_sd_subsets"] = v[:, 2].std()
        rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + "type_entropies_reclustered_events.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 220)
g = per.drop(columns=["seed", "low_n"]).groupby("epoch")
print(g.mean().round(3).T.to_string()); print(g.std().round(3).T.to_string()); print(g.count().n_event.to_string())
for c in ("all_H_O", "all_H_type", "all_H_O_given_T", "all_H_T_given_O", "eq250_H_O", "eq250_H_type", "eq250_H_O_given_T", "eq250_H_T_given_O"):
    w = per.pivot(index="seed", columns="epoch", values=c).dropna(subset=[250, 1499])
    dd = w[1499] - w[250]
    print(c, "1499-250 mean %.3f, higher %d of %d, p %.3f" % (dd.mean(), (dd > 0).sum(), len(dd), wilcoxon(dd).pvalue))
