import sys, json
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"
EPOCHS = (0, 10, 20, 30, 40, 50, 100)
N, NSUB = int(sys.argv[1]), 100


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


def fit(j, obj):
    x = ((j - j.mean((0, 1))) / np.maximum(j.std((0, 1)), 1e-6)).reshape(len(j), -1)
    if np.ptp(x, axis=0).max() < 1e-6:
        return (np.nan,) * 4
    lab = KMeans(8, n_init=10, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(x))
    t = pd.crosstab(obj, lab).values.astype(float)
    ht, ho, hj = H(t.sum(0)), H(t.sum(1)), H(t.ravel())
    return ho, ht, hj - ht, hj - ho


rows = []
for seed in range(100, 110):
    rng = np.random.default_rng(seed)
    for epoch in EPOCHS:
        d = np.load(f"ev/agent_{seed}_{epoch:06d}.npz")
        js = json.load(open(f"ev/agent_{seed}_{epoch:06d}.json"))
        obj = np.array([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])])
        idx = np.where(d["own_t"] >= 0)[0]
        r = dict(seed=seed, epoch=epoch, n_event=len(idx), e_own=js["e_own"], lost=js["lost"], lost_restricted=js["lost_restricted"],
                 e_same=js["e_same"], e_other=js["e_other"], lost_episode_window=js["lost_episode_window"], old_gain_lost=js["old_gain_lost"])
        if len(idx) >= 20:
            r.update(zip(("all_H_O", "all_H_type", "all_H_O_given_T", "all_H_T_given_O"), fit(d["joints"][idx].astype(float), obj[idx])))
        if len(idx) >= N:
            v = np.array([fit(d["joints"][s].astype(float), obj[s]) for s in (rng.choice(idx, N, replace=False) for _ in range(NSUB))])
            r.update(zip((f"eq{N}_H_O", f"eq{N}_H_type", f"eq{N}_H_O_given_T", f"eq{N}_H_T_given_O"), np.nanmean(v, 0)))
        rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + ("type_entropies_early_events.csv" if N == 100 else f"type_entropies_early_events_n{N}.csv"), index=False, float_format="%.4f")
pd.set_option("display.width", 220)
print(per.pivot(index="seed", columns="epoch", values="n_event").to_string())
g = per.drop(columns="seed").groupby("epoch")
print(g.mean().round(3).T.to_string()); print(g.std().round(3).T.to_string()); print(g.count().n_event.to_string())
for c in per.columns[2:]:
    w = per.pivot(index="seed", columns="epoch", values=c)
    for e in (50, 100):
        ok = w[[0, e]].dropna()
        if len(ok) >= 5 and (ok[e] - ok[0]).abs().sum() > 0:
            dd = ok[e] - ok[0]
            print(f"{c} {e}-0 mean {dd.mean():.3f}, higher {(dd > 0).sum()} of {len(dd)}, p {wilcoxon(dd).pvalue:.3f}")
