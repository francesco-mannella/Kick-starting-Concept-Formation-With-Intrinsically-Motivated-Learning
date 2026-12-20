import numpy as np, pandas as pd

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"
SHUFFLES = 200


def between(x, labels):
    y = x - x.mean(0)
    return sum((labels == g).sum() * (y[labels == g].mean(0) ** 2).sum() for g in np.unique(labels)) / (y ** 2).sum()


rows = []
for cond in ("agent", "parasite"):
    for epoch in (0, 250, 500, 1000, 1499):
        for seed in range(100, 110):
            d = np.load(f"g/{cond}_{seed}_{epoch:06d}.npz")
            a = np.load(f"a/aff_{seed}.npz")
            assert (d["episode"].reshape(360, 149) == np.arange(360)[:, None]).all()
            joints = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(360, 149, 5)[:, :100]], 1).astype(float)
            x = ((joints - joints.mean((0, 1))) / np.maximum(joints.std((0, 1)), 1e-6)).reshape(360, -1)
            raw = joints.reshape(360, -1)
            size = d["ctx"].astype(int)
            rot = np.unique(np.round(d["rot0"], 3), return_inverse=True)[1]
            obj = size * 10 + rot
            rng = np.random.default_rng(seed)
            null = [between(x, rng.permutation(obj)) for _ in range(SHUFFLES)]
            rows.append(dict(condition=cond, seed=seed, epoch=epoch, eta2_object=between(x, obj), null_mean=np.mean(null),
                             null_p95=np.percentile(null, 95), eta2_size=between(x, size), eta2_rotation=between(x, rot),
                             eta2_object_radians=between(raw, obj),
                             rms_spread_rad=np.sqrt(((raw - raw.mean(0)) ** 2).mean())))
per = pd.DataFrame(rows)
flat = per.rms_spread_rad < 1e-3
per.loc[flat, [c for c in per if c.startswith(("eta2", "null"))]] = np.nan
print("runs with no movement variation (set to NaN):", per[flat][["condition", "seed", "epoch"]].values.tolist())
per.to_csv(D + "eta2_object_epochs.csv", index=False, float_format="%.5f")
pd.set_option("display.width", 200)
g = per.drop(columns="seed").groupby(["condition", "epoch"])
print(g.mean().round(3).to_string())
print(g.std()[["eta2_object", "rms_spread_rad"]].round(3).to_string())
print((per.assign(above=per.eta2_object > per.null_p95).groupby(["condition", "epoch"]).above.sum()).to_string())
from scipy.stats import wilcoxon
w = per[per.condition == "agent"].pivot(index="seed", columns="epoch", values="eta2_object")
for e in (250, 500, 1000, 1499):
    print("agent", e, "vs 0: seeds higher", int((w[e] > w[0]).sum()), "p", round(wilcoxon(w[e] - w[0]).pvalue, 3))
