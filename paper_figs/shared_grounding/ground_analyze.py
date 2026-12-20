from pathlib import Path
import numpy as np
import pandas as pd

R = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb/analysis/grounding"
ONSET, SHUFFLES = 50, 200
NAMES = ["none", "left_inner", "right_inner", "both_inner", "outer"]


def category(x, th):
    left, right = x[..., 6:20].max(-1) > th, x[..., 20:34].max(-1) > th
    outer = x[..., np.r_[0:6, 34:40]].max(-1) > th
    return np.where(left & right, 3, np.where(left, 1, np.where(right, 2, np.where(outer, 4, 0))))


def mi(a, b):
    p = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(p, (a, b), 1)
    p /= p.sum()
    q = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)
    return (p[p > 0] * np.log2(p[p > 0] / q[p > 0])).sum()


def shuffled(pred, real, node, cell, rng, info=False):
    groups = [np.where(cell == c)[0] for c in np.unique(cell)]
    cmi = lambda nd: sum(len(g) * mi(nd[g], real[g]) for g in groups) / len(real)
    acc, null, inull = (pred == real).mean(), [], []
    for _ in range(SHUFFLES):
        order = np.arange(len(real))
        for g in groups:
            order[g] = rng.permutation(g)
        null.append((pred[order] == real).mean())
        if info:
            inull.append(cmi(node[order]))
    out = dict(accuracy=acc, null=np.mean(null), excess=acc - np.mean(null))
    if info:
        out["cmi_excess_bits"] = cmi(node) - np.mean(inull)
    return out


def measures(path, th):
    d = np.load(path)
    f = pd.DataFrame(dict(ep=d["episode"], goal=d["goal_id"], t=d["t"], row=np.arange(len(d["t"]))))
    seg = f.groupby(["ep", "goal"], sort=True).agg(start=("t", "min"), end=("t", "max"), first=("row", "first"), last=("row", "last")).reset_index()
    ep = seg.ep.values
    cell = d["ctx"][ep] * 10 + np.unique(np.round(d["rot0"], 3), return_inverse=True)[1][ep]
    xy = d["goal_xy"][seg["first"].values].astype(int)
    node = xy[:, 0] * 10 + xy[:, 1]
    proto_cat = category(d["proto"], th)
    pred = proto_cat[node]
    real = category(d["touch"][seg["last"].values], th)
    rng = np.random.default_rng(0)
    out = shuffled(pred, real, node, cell, rng, info=True)
    out["contact"] = (real > 0).mean()
    out["goals"] = len(seg)
    ran_out = seg.end.values == d["t"].max()
    for label, sel in (("switched", ~ran_out), ("to_end", ran_out)):
        out[f"excess_{label}"] = shuffled(pred[sel], real[sel], node[sel], cell[sel], rng)["excess"] if sel.sum() > 1 else np.nan
        out[f"goals_{label}"] = sel.sum()
    before = category(d["touch"][seg["first"].values], th)
    order = np.minimum(seg.groupby("ep").cumcount().values, 9)
    out["excess_at_goal_start"] = shuffled(pred, before, node, cell, rng)["excess"]
    out["excess_within_start_touch"] = shuffled(pred, real, node, cell * 10 + before, rng)["excess"]
    out["excess_within_goal_order"] = shuffled(pred, real, node, cell * 10 + order, rng)["excess"]
    changed = real != before
    out["changed_fraction"] = changed.mean()
    out["excess_changed_goals"] = shuffled(pred[changed], real[changed], node[changed], cell[changed], rng)["excess"] if changed.sum() > 1 else np.nan
    first = seg.start.values == ONSET
    out["first_goal_nodes_per_object"] = np.mean([len(np.unique(node[first & (cell == c)])) for c in np.unique(cell)])
    for i, name in enumerate(NAMES):
        out[f"pred_{name}"] = (pred == i).mean()
        out[f"real_{name}"] = (real == i).mean()
        out[f"nodes_{name}"] = (proto_cat == i).sum()
    return out


rows = []
for path in sorted(R.glob("*.npz")):
    cond, seed, epoch = path.stem.split("_")
    for th in (0.5, 0.25):
        rows.append(dict(condition=cond, seed=int(seed), epoch=int(epoch), threshold=th, **measures(path, th)))
per = pd.DataFrame(rows).sort_values(["threshold", "condition", "epoch", "seed"])
per.to_csv(R / "grounding_per_seed.csv", index=False)
long = per.melt(["condition", "seed", "epoch", "threshold"], var_name="measure")
table = long.groupby(["threshold", "measure", "condition", "epoch"]).value.agg(["mean", "std", "count"]).reset_index().rename(columns={"std": "sd", "count": "seeds"})
table.to_csv(R / "grounding_table.csv", index=False)
pd.set_option("display.width", 200)
x = table[table.threshold == 0.5]
for m in ("excess_at_goal_start", "excess_within_start_touch", "excess_within_goal_order", "excess_changed_goals", "changed_fraction", "first_goal_nodes_per_object", "excess", "accuracy", "null", "contact"):
    print("==", m); print(x[x.measure == m].pivot(index="epoch", columns="condition", values="mean").round(3).to_string())
    print("sd at 1499", x[(x.measure == m) & (x.epoch == 1499)].set_index("condition").sd.round(3).to_dict())
from scipy.stats import wilcoxon
last = per[(per.threshold == 0.5) & (per.epoch == 1499)]
for m in ("excess", "excess_at_goal_start", "excess_within_start_touch", "excess_within_goal_order", "excess_changed_goals", "cmi_excess_bits"):
    w = last.pivot(index="seed", columns="condition", values=m)
    for other in ("parasite", "former"):
        diff = (w.agent - w[other]).dropna()
        print(m, "agent-" + other, round(diff.mean(), 3), int((diff > 0).sum()), "/", len(diff), "p", round(wilcoxon(diff).pvalue, 3))
