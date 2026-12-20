import pickle, inspect, re
from argparse import Namespace
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import label
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import affordance_page as ap, behaviour_affordance as ba
d = pickle.load(open("fig4_roll.pkl", "rb")); P = d["policy"].T[:100]
for k in range(6, 11):
    y = KMeans(k, n_init=50, random_state=0).fit_predict(P)
    print("k", k, "components", [int(label(y.reshape(10, 10) == c)[1]) for c in range(k)], "sil", round(silhouette_score(P, y), 3), "sizes", sorted(np.bincount(y).tolist(), reverse=True))
A = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray/analysis"
q = ap.load("aff", Namespace(root=str(A / "aff_records"), out=str(A), last=150), 100)
j = q["joints"]; mu, sd = j.mean((0, 1)), np.maximum(j.std((0, 1)), 1e-6)
z = ((j - mu) / sd).reshape(len(j), -1); pca = PCA(10, random_state=0).fit(z)
x = pca.transform(z); assert np.allclose(np.abs(x), np.abs(ba.behaviour_features(j)), atol=1e-6)
m = ba.kmeans(x, 8); order = np.argsort(-np.bincount(m.labels_))
t = pd.read_csv("../cand/s100_317_7_1/final/trajectory_df.csv"); t = t[(t.episode_id == 7) & (t.e_seed == 317)] if "e_seed" in t else t[t.episode_id == 7]
dj = t[["d1", "d2", "d3", "d4", "d5"]].values[:101]
dist = np.linalg.norm(m.cluster_centers_ - pca.transform(((dj - mu) / sd).reshape(1, -1)), axis=1)
print("demo len", len(dj), "range demo", dj.min().round(2), dj.max().round(2), "range test", j.min().round(2), j.max().round(2))
print("demo type", int(np.where(order == dist.argmin())[0][0]) + 1, "dists by type", dist[order].round(1).tolist())
