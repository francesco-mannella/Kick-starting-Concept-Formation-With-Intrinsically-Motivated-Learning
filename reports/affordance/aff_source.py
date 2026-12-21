import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

import behaviour_affordance as ba
import size_effect as se

BASE = "/home/fmannella/tmp/kss/ln/affordance"
SEEDS = range(100, 110)


def knn_info(x, labels, k_nn=10, n_null=20):
    _, y = np.unique(labels, return_inverse=True)
    k = y.max() + 1
    p = np.bincount(y) / len(y)
    h = -(p * np.log2(p)).sum()

    def gain(y):
        ll = 0.0
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
            m = KNeighborsClassifier(k_nn).fit(x[tr], y[tr])
            prob = np.full((len(te), k), 0.01 / k)
            prob[:, m.classes_] += m.predict_proba(x[te])
            ll -= np.log2(prob[np.arange(len(te)), y[te]] / prob.sum(1)).sum()
        return h - ll / len(y)

    rng = np.random.default_rng(0)
    return float((gain(y) - np.mean([gain(rng.permutation(y)) for _ in range(n_null)])) / h)


def one(args):
    name, seed = args
    z = dict(np.load(f"{BASE}/{name}/aff_{seed}.npz"))
    labels, onset = z["labels"], int(z["onset"])
    cell = np.eye(9)[se.cell_labels(z["ctx"], z["rot0"])]
    std = lambda a: (a - a.mean()) / a.std()
    rd, st = std(z["rot"] - z["rot0"]), std(z["stretch"])
    inter = np.c_[cell, cell * rd[:, None], cell * st[:, None], cell * (rd * st)[:, None], cell * (rd ** 2)[:, None], cell * (st ** 2)[:, None]]
    objects = np.c_[np.eye(3)[np.asarray(z["ctx"]) - 1] * 10, std(z["rot"]), std(z["stretch"])]
    joints49 = z["joints"][:, onset - 2]
    out = {"visual": ba.information(z["visual"], labels),
           "eye": ba.information(z["eye"], labels) if z["eye"].std(0).max() > 1e-9 else 0.0,
           "joints49": ba.information(joints49, labels) if joints49.std(0).max() > 1e-9 else 0.0,
           "object_interactions": ba.information(inter, labels), "object_knn": knn_info(objects, labels),
           "visual_knn": knn_info(z["visual"], labels),
           "eye_sd": float(z["eye"].std(0).max()), "joints49_sd": float(joints49.std(0).max())}
    return out


if __name__ == "__main__":
    summary = {n: json.load(open(f"{BASE}/{n}/summary.json")) for n in ("min", "knorm")}
    with ProcessPoolExecutor(10) as pool:
        res = {n: list(pool.map(one, [(n, s) for s in SEEDS])) for n in summary}
    for key in res["min"][0]:
        a, b = (np.array([r[key] for r in res[n]]) for n in res)
        print(f"{key:<22}{a.mean():8.3f}{b.mean():8.3f}")
    for n in res:
        v = np.array([summary[n][str(s)]["info_before"] - res[n][i]["object_interactions"] for i, s in enumerate(SEEDS)])
        print(n, "before minus object_interactions", round(float(v.mean()), 3), f"{int((v > 0).sum())}/10", round(float(wilcoxon(v).pvalue), 4))
        for key in ("max_match_cost_norm", "max_match_within", "touch_cost_norm"):
            v = [summary[n][str(s)][key] for s in SEEDS]
            print(n, key, "median", round(float(np.median(v)), 3), "per seed", " ".join(f"{x:.2f}" for x in v))
    ks = [summary[n][str(s)]["k"] for n in summary for s in SEEDS]
    for key in ("touch_kept_within", "touch_cost_norm", "max_match_cost_norm", "info_before"):
        r = spearmanr(ks, [summary[n][str(s)][key] for n in summary for s in SEEDS])
        print("k vs", key, "rho", round(float(r.statistic), 2), "p", round(float(r.pvalue), 3))
