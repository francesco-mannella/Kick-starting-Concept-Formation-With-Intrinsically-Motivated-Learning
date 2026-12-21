import numpy as np, pandas as pd
from scipy.stats import wilcoxon

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"


def between(x, labels):
    y = x - x.mean(0)
    return sum((labels == g).sum() * (y[labels == g].mean(0) ** 2).sum() for g in np.unique(labels)) / (y ** 2).sum()


rows = []
for cond in ("agent", "parasite"):
    for epoch in (0, 250, 500, 1000, 1499):
        for seed in range(100, 110):
            d = np.load(f"g/{cond}_{seed}_{epoch:06d}.npz")
            a = np.load(f"a/aff_{seed}.npz")
            joints = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
            touched = np.maximum.accumulate(d["touch"].reshape(360, 149, 40).any(2), axis=1)
            obj = d["ctx"].astype(int) * 10 + np.unique(np.round(d["rot0"], 3), return_inverse=True)[1]
            rng = np.random.default_rng(seed)
            for step in (55, 60, 65):
                free = ~touched[:, step - 50]
                x = joints[free, 1:step - 49 + 1].reshape(free.sum(), -1)
                r = dict(condition=cond, seed=seed, epoch=epoch, last_step=step, untouched=int(free.sum()),
                         rms_spread_rad=np.sqrt(((x - x.mean(0)) ** 2).mean()), eta2_object=np.nan, null_mean=np.nan, null_p95=np.nan)
                if r["rms_spread_rad"] > 1e-3 and free.sum() >= 90:
                    x = (joints - joints.mean((0, 1))) / np.maximum(joints.std((0, 1)), 1e-6)
                    x = x[free, 1:step - 49 + 1].reshape(free.sum(), -1)
                    null = [between(x, rng.permutation(obj[free])) for _ in range(200)]
                    r.update(eta2_object=between(x, obj[free]), null_mean=np.mean(null), null_p95=np.percentile(null, 95))
                rows.append(r)
per = pd.DataFrame(rows)
per.to_csv(D + "eta2_object_precontact_epochs.csv", index=False, float_format="%.5f")
g = per.drop(columns="seed").groupby(["condition", "last_step", "epoch"])
t = g.mean().assign(sd=g.eta2_object.std(), seeds=g.eta2_object.count())
print(t.round(3).to_string())
for step in (55, 60, 65):
    w = per[(per.condition == "agent") & (per.last_step == step)].pivot(index="seed", columns="epoch", values="eta2_object").dropna()
    print("agent step", step, "1499 vs 0: higher", int((w[1499] > w[0]).sum()), "of", len(w), "p", round(wilcoxon(w[1499] - w[0]).pvalue, 3))
    v = per[(per.condition == "parasite") & (per.last_step == step) & (per.epoch == 1499)].set_index("seed").eta2_object
    d = (w[1499] - v.reindex(w.index)).dropna()
    print("agent vs parasite at 1499: higher", int((d > 0).sum()), "of", len(d), "p", round(wilcoxon(d).pvalue, 3))
