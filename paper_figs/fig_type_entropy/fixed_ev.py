import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"
EPOCHS = (0, 250, 500, 1000, 1499)
NMIN, NSUB = 30, 100


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


def ent(types, obj):
    t = pd.crosstab(obj, types).values.astype(float)
    ht, ho, hj = H(t.sum(0)), H(t.sum(1)), H(t.ravel())
    return ho, ht, hj - ht, hj - ho


def load(cond, seed, epoch):
    d = np.load(f"g/{cond}_{seed}_{epoch:06d}.npz")
    a = np.load(f"a/aff_{seed}.npz")
    j = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
    obj = np.array([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])])
    return j, obj


def metrics(lab, un, obj, idx):
    l, u, o = lab[idx], un[idx], obj[idx]
    out = dict(zip(("H_O_9", "H_type_9", "H_O_given_T_9", "H_T_given_O_9"), ent(np.where(u, 8, l), o)))
    a = ~u
    if a.sum() >= 2 and len(np.unique(l[a])) > 1:
        out.update(zip(("H_O", "H_type", "H_O_given_T", "H_T_given_O"), ent(l[a], o[a])))
    return out


rows = []
for cond in ("agent", "parasite"):
    for seed in range(100, 110):
        j, _ = load(cond, seed, 1499)
        if np.ptp(j.reshape(360, -1), axis=0).max() < 1e-3:
            rows += [dict(condition=cond, seed=seed, epoch=e) for e in EPOCHS]
            continue
        mu, sd = j.mean((0, 1)), np.maximum(j.std((0, 1)), 1e-6)
        flat = lambda z: ((z - mu) / sd).reshape(len(z), -1)
        pca = PCA(10, random_state=0).fit(flat(j))
        km = KMeans(8, n_init=10, random_state=0).fit(pca.transform(flat(j)))
        cut = np.percentile(np.linalg.norm(pca.transform(flat(j)) - km.cluster_centers_[km.labels_], axis=1), 95)
        per = {}
        for epoch in EPOCHS:
            jj, oo = load(cond, seed, epoch)
            dd = np.linalg.norm(pca.transform(flat(jj))[:, None] - km.cluster_centers_[None], axis=2)
            ev = np.load(f"ev/{cond}_{seed}_{epoch:06d}.npz")["own_t"] >= 0
            per[epoch] = (dd.argmin(1), dd.min(1) > cut, oo, np.where(ev)[0])
        nmin = min(len(v[3]) for v in per.values())
        rng = np.random.default_rng(seed)
        for epoch, (lab, un, oo, idx) in per.items():
            r = dict(condition=cond, seed=seed, epoch=epoch, n_event=len(idx), n_equal=nmin)
            if len(idx) >= NMIN or (cond == "agent" and len(idx) >= 2):
                r["frac_unassigned"] = un[idx].mean()
                r.update(metrics(lab, un, oo, idx))
                r["H_O_given_T_over_H_O_9"] = r["H_O_given_T_9"] / r["H_O_9"]
                if nmin >= NMIN or cond == "agent":
                    subs = [metrics(lab, un, oo, rng.choice(idx, nmin, replace=False)) for _ in range(NSUB)]
                    for k in subs[0]:
                        v = [s[k] for s in subs if k in s]
                        if len(v) > NSUB / 2:
                            r[f"eq_{k}"] = np.mean(v)
                    r["eq_frac_unassigned"] = np.mean([un[rng.choice(idx, nmin, replace=False)].mean() for _ in range(NSUB)])
            if epoch >= 250 and len(idx) >= 250:
                subs = [metrics(lab, un, oo, rng.choice(idx, 250, replace=False)) for _ in range(NSUB)]
                for k in subs[0]:
                    r[f"eq250_{k}"] = np.mean([s[k] for s in subs if k in s])
            rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + "type_entropies_fixed_vocab_events.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
g = per.drop(columns="seed").groupby(["condition", "epoch"])
print(g.mean().round(3).T.to_string())
print(g.count()[["n_event", "H_T_given_O_9" if False else "H_type_9"]].T.to_string())
for cond in ("agent", "parasite"):
    for c in ("n_event", "frac_unassigned", "H_O_9", "H_O_given_T_9", "H_T_given_O_9", "H_O_given_T_over_H_O_9", "eq_H_O_given_T_9", "eq_H_T_given_O_9", "eq_frac_unassigned", "eq250_H_O_9", "eq250_H_O_given_T_9", "eq250_H_T_given_O_9", "eq250_H_type_9"):
        if c not in per:
            continue
        lo = 250 if c.startswith("eq250") else 0
        w = per[per.condition == cond].pivot(index="seed", columns="epoch", values=c).dropna(subset=[lo, 1499])
        if len(w) >= 5:
            d = w[1499] - w[lo]
            print(cond, c, "1499-%d mean %.3f, higher %d of %d, p %.3f" % (lo, d.mean(), (d > 0).sum(), len(d), wilcoxon(d).pvalue))
print(per[per.condition == "agent"].pivot(index="seed", columns="epoch", values="n_event").to_string())
