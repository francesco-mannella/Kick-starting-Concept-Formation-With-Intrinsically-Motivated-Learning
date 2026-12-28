import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
import affordance_page as ap
import behaviour_affordance as ba
from ent_stats import first_goal

A, seed = Path(sys.argv[1]), int(sys.argv[3])
d = ap.load("aff", Namespace(root=str(A / "aff_records"), out=str(A), last=150), seed)
full = first_goal(d["full"], np.load(A / f"aff_records/aff_{seed}.npz")["event_t"])
joints = full[..., :5]
x = ba.behaviour_features(joints)
k = 8
labels = ba.kmeans(x, k).labels_
size = np.asarray(d["ctx"]) - 1
rot = np.unique(np.round(d["rot0"], 2), return_inverse=True)[1]
order = np.argsort(-np.bincount(labels, minlength=k))
pts = ap.chain(full).reshape(len(labels), -1, 9, 2)
np.savez(sys.argv[2],
         joints=np.stack([joints[labels == c].mean(0) for c in order]),
         arm=np.stack([pts[labels == c].mean(0)[[0, -1]] for c in order]),
         tips=np.stack([pts[labels == c].mean(0)[:, [5, 8]] for c in order]),
         comp=np.stack([[[np.sum((labels == c) & (size == s) & (rot == r)) for r in range(3)] for s in range(3)] for c in order]),
         low=pts.min((0, 1, 2)) - 1, high=pts.max((0, 1, 2)) + 1)
print("k", k, "episodes", np.bincount(labels)[order].tolist(), "joints", joints.shape)
print("silhouette", {q: round(float(silhouette_score(x, ba.kmeans(x, q).labels_)), 3) for q in (3, 8, 12, 16)})
runs = [KMeans(k, n_init=1, random_state=i).fit_predict(x) for i in range(10)]
print("adjusted Rand index, repeated runs", round(float(np.mean([ari(a, b) for a, b in combinations(runs, 2)])), 3), "Ward", round(ari(labels, AgglomerativeClustering(k).fit_predict(x)), 3))
