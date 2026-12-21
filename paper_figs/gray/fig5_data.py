import sys
from argparse import Namespace
from pathlib import Path
import numpy as np
import affordance_page as ap
import behaviour_affordance as ba

A = Path(sys.argv[1])
d = ap.load("aff", Namespace(root=str(A / "aff_records"), out=str(A), last=150), int(sys.argv[3]))
x = ba.behaviour_features(d["joints"])
k, _ = ba.choose_k(x)
labels = ba.kmeans(x, k).labels_
size = np.asarray(d["ctx"]) - 1
rot = np.unique(np.round(d["rot0"], 2), return_inverse=True)[1]
points = ap.chain(d["full"])
order = np.argsort(-np.bincount(labels, minlength=k))
pts = points.reshape(len(labels), -1, 9, 2)
np.savez(sys.argv[2],
         joints=np.stack([d["joints"][labels == c].mean(0) for c in order]),
         arm=np.stack([pts[labels == c].mean(0)[[0, -1]] for c in order]),
         tips=np.stack([pts[labels == c].mean(0)[:, [5, 8]] for c in order]),
         comp=np.stack([[[np.sum((labels == c) & (size == s) & (rot == r)) for r in range(3)] for s in range(3)] for c in order]),
         low=pts.min((0, 1, 2)) - 1, high=pts.max((0, 1, 2)) + 1)
print("k", k, "episodes", np.bincount(labels)[order].tolist(), "points", points.shape, "d", d["joints"].shape)
