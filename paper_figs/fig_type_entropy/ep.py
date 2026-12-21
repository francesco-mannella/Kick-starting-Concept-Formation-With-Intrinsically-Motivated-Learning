import numpy as np, pandas as pd
import behaviour_affordance as ba

D = "/home/fmannella/tmp/kss/paper_figs/knorm2sigma3inv001gfb/"


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


pre = []
for seed in range(100, 110):
    a = np.load(f"a/aff_{seed}.npz")
    pre.append(a["joints"][:, 49])
pre = np.stack(pre)
print("step-49 posture spread over episodes and seeds", float(np.ptp(pre.reshape(-1, 5), axis=0).max()))

rows = []
for epoch in (0, 250, 500, 1000, 1499):
    for seed in range(100, 110):
        d = np.load(f"g/agent_{seed}_{epoch:06d}.npz")
        a = np.load(f"a/aff_{seed}.npz")
        n = 360
        assert len(d["t"]) == n * 149 and (d["episode"].reshape(n, 149) == np.arange(n)[:, None]).all() and (d["t"].reshape(n, 149) == np.arange(50, 199)).all()
        joints = np.concatenate([a["joints"][:, 49:50], d["joints"].reshape(n, 149, 5)[:, :100]], 1)
        if epoch == 1499:
            assert np.array_equal(joints, a["joints"][:, 49:150].astype(joints.dtype)), f"1499 joints differ for {seed}"
        cell = np.array([f"{c}_{r:.3f}" for c, r in zip(a["ctx"], a["rot0"])])
        assert (a["ctx"] == d["ctx"]).all() and np.allclose(a["rot0"], d["rot0"])
        distinct = len(np.unique(np.round(joints.reshape(n, -1), 2), axis=0))
        x = ba.behaviour_features(joints)
        sil_k, _ = ba.choose_k(x)
        for name, k in (("per_seed_k", sil_k), ("k8", 8)):
            labels = ba.kmeans(x, k).labels_
            table = pd.crosstab(cell, labels).values.astype(float)
            h_t, h_o, h_j = H(table.sum(0)), H(table.sum(1)), H(table.ravel())
            rows.append(dict(types=name, epoch=epoch, seed=seed, k=table.shape[1], H_type=h_t, H_type_given_object=h_j - h_o,
                             H_object_given_type=h_j - h_t, I_object_type=h_t + h_o - h_j, effective_types_per_object=2 ** (h_j - h_o),
                             effective_objects_per_type=2 ** (h_j - h_t), distinct_trajectories=distinct,
                             smallest_type_episodes=int(table.sum(0).min())))
per = pd.DataFrame(rows)
stats = per.drop(columns="seed").groupby(["types", "epoch"]).agg(["mean", "std"])
out = per.astype({"seed": str})
for stat, label in (("mean", "mean"), ("std", "sd")):
    s = stats.xs(stat, axis=1, level=1).reset_index()
    s["seed"] = label
    out = pd.concat([out, s])
out.to_csv(D + "type_entropies_epochs.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 220)
print(out[out.seed.isin(["mean", "sd"])].round(3).to_string(index=False))
print(per[(per.epoch == 1499) & (per.seed == 107)].round(3).to_string(index=False))
print(per[per.types == "k8"].pivot(index="seed", columns="epoch", values="distinct_trajectories").to_string())
print(per[per.types == "k8"].pivot(index="seed", columns="epoch", values="smallest_type_episodes").to_string())
old = pd.read_csv(D + "type_entropies.csv")
old = old[~old.seed.astype(str).isin(["mean", "sd"])].astype({"seed": int}).set_index(["types", "seed"])
new = per[per.epoch == 1499].set_index(["types", "seed"])
for c in ("k", "H_type", "H_type_given_object", "H_object_given_type", "I_object_type"):
    print("1499 max difference from type_entropies.csv", c, float((new[c] - old[c]).abs().max()))
