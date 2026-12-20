import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


def ent(types, obj):
    if len(types) < 2:
        return (np.nan,) * 3
    t = pd.crosstab(obj, types).values.astype(float)
    ht, ho, hj = H(t.sum(0)), H(t.sum(1)), H(t.ravel())
    return ht, hj - ht, hj - ho


def load(cond, seed, epoch):
    d = np.load(f"g/{cond}_{seed}_{epoch:06d}.npz")
    a = np.load(f"a/aff_{seed}.npz")
    j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
    obj = np.array([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])])
    return j, obj


rows = []
for cond in ("agent", "parasite"):
    for seed in range(100, 110):
        j, obj = load(cond, seed, 1499)
        mu, sd = j.mean((0, 1)), np.maximum(j.std((0, 1)), 1e-6)
        flat = lambda z: ((z - mu) / sd).reshape(len(z), -1)
        degenerate = np.ptp(j.reshape(360, -1), axis=0).max() < 1e-3
        if not degenerate:
            pca = PCA(10, random_state=0).fit(flat(j))
            km = KMeans(8, n_init=10, random_state=0).fit(pca.transform(flat(j)))
            dist = np.linalg.norm(pca.transform(flat(j)) - km.cluster_centers_[km.labels_], axis=1)
            cut = np.percentile(dist, 95)
        for epoch in (0, 250, 500, 1000, 1499):
            r = dict(condition=cond, seed=seed, epoch=epoch)
            if True:
                if degenerate:
                    rows.append(r); continue
                jj, oo = load(cond, seed, epoch)
                z = pca.transform(flat(jj))
                dd = np.linalg.norm(z[:, None] - km.cluster_centers_[None], axis=2)
                lab, near = dd.argmin(1), dd.min(1)
                un = near > cut
                r["frac_unassigned"] = un.mean()
                r["H_type_all"], r["H_O_given_T_all"], r["H_T_given_O_all"] = ent(lab, oo)
                r["H_type"], r["H_O_given_T"], r["H_T_given_O"] = ent(lab[~un], oo[~un])
                lab9 = np.where(un, 8, lab)
                r["H_type_9"], r["H_O_given_T_9"], r["H_T_given_O_9"] = ent(lab9, oo)
                r["types_used"] = len(np.unique(lab[~un]))
            rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + "type_entropies_fixed_vocab.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 220)
g = per.drop(columns="seed").groupby(["condition", "epoch"])
print(g.mean().round(3).to_string())
print(g.std()[["frac_unassigned", "H_type", "H_O_given_T", "H_T_given_O", "H_O_given_T_9", "H_T_given_O_9"]].round(3).to_string())
old = pd.read_csv(D + "type_entropies.csv")
old = old[old.types == "k8"]
old = old[~old.seed.astype(str).isin(["mean", "sd"])].astype({"seed": int}).set_index("seed")
a = per[(per.condition == "agent") & (per.epoch == 1499)].set_index("seed")
print("1499 vs Fig 7 (agent, all episodes) max diff H_T, H_O|T, H_T|O:", [float((a[c] - old[o]).abs().max()) for c, o in (("H_type_all", "H_type"), ("H_O_given_T_all", "H_object_given_type"), ("H_T_given_O_all", "H_type_given_object"))])
print("Fig 7 mean H(O|T) %.3f H(T|O) %.3f; assigned-only 1499 %.3f %.3f" % (old.H_object_given_type.mean(), old.H_type_given_object.mean(), a.H_O_given_T.mean(), a.H_T_given_O.mean()))
for cond in ("agent", "parasite"):
    for c in ("frac_unassigned", "H_type", "H_O_given_T", "H_T_given_O", "H_O_given_T_9", "H_T_given_O_9", "H_type_9"):
        w = per[per.condition == cond].pivot(index="seed", columns="epoch", values=c).dropna(subset=[0, 1499])
        d = w[1499] - w[0]
        print(cond, c, "1499-0 mean %.3f, higher %d of %d, p %.3f" % (d.mean(), (d > 0).sum(), len(d), wilcoxon(d).pvalue))
