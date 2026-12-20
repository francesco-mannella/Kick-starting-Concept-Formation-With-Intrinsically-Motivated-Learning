from pathlib import Path
import sys, numpy as np, pandas as pd
import behaviour_affordance as ba

R = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb/analysis"


def H(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log2(p)).sum()


rows = []
for seed in range(100, 110):
    d = np.load(R / f"aff_records/aff_{seed}.npz")
    cell = np.array([f"{c}_{r:.3f}" for c, r in zip(d["ctx"], d["rot0"])])
    x = ba.behaviour_features(d["joints"][:, 49:150])
    k, _ = ba.choose_k(x)
    for name, labels in (("per_seed_k", ba.kmeans(x, k).labels_), ("k8", ba.kmeans(x, 8).labels_)):
        table = pd.crosstab(cell, labels).values.astype(float)
        assert table.shape[0] == 9 and (table.sum(1) == 40).all()
        h_t, h_o, h_joint = H(table.sum(0)), H(table.sum(1)), H(table.ravel())
        rows.append(dict(types=name, seed=seed, k=table.shape[1], H_type=h_t, H_type_given_object=h_joint - h_o,
                         H_object_given_type=h_joint - h_t, I_object_type=h_t + h_o - h_joint,
                         effective_types_per_object=2 ** (h_joint - h_o), effective_objects_per_type=2 ** (h_joint - h_t)))
    c = ba.composition(ba.kmeans(x, k).labels_, np.unique(cell, return_inverse=True)[1], k)
    print(seed, "k", k, "cells_per_cluster", round(c["cells_per_cluster"], 2), "clusters_per_cell", round(c["clusters_per_cell"], 2))

per = pd.DataFrame(rows)
summary = per.drop(columns="seed").groupby("types").agg(["mean", "std"])
out = per.astype({"seed": str})
for stat in ("mean", "std"):
    s = summary.xs(stat, axis=1, level=1).reset_index()
    s["seed"] = "sd" if stat == "std" else "mean"
    out = pd.concat([out, s])
out.to_csv(R / "type_entropies.csv", index=False, float_format="%.4f")
print(out.round(3).to_string(index=False))
