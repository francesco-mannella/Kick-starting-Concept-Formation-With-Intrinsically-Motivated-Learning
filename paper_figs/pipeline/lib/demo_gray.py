import os
DS = int(os.environ["DEMO_SEED"])
from config import STUDY, SWEEP, AN, OUT, LAST
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import __main__
from SMMain import Main
from SMEnv import SMEnv
import emp2
__main__.Main = Main
s = json.load(open(f"seq_{DS}.json"))
seqs = s["seqs"]
side = int(round(len(s["G"]) ** 0.5))


def most_different_postures():
    """Episode of the first (largest) of the six clusters of Fig S3e with the largest minimum distance between the final postures of its distinct goals."""
    cl = np.array(json.load(open(f"clusters_{DS}.json"))["cl"])
    ends = [[i for i in range(len(q)) if i == len(q) - 1 or q[i + 1] != q[i]] for q in seqs]
    has3 = [i for i, e in enumerate(ends) if len(e) >= 3]
    assert len(has3) == len(cl)
    first = np.argsort(-np.bincount(cl), kind="stable")[0]
    eps = [i for i, c in zip(has3, cl) if c == first]
    dist = {}
    for r in sorted({i % 20 for i in eps}):
        tr = emp2.Agent(SWEEP, DS, LAST, r, 20, 200).run(raw=True)
        for j, (_, e) in enumerate(tr.groupby("episode_id", sort=True)):
            i = j * 20 + r
            if i in eps:
                g = e.groupby("goal_id", sort=True)[emp2.D + ["prototype_x", "prototype_y"]].last().values
                assert (np.round(g[:, 5:]).astype(int) @ [side, 1]).tolist() == seqs[i]
                dist[i] = min(np.linalg.norm(a - b) for a, b in itertools.combinations(g[ends[i], :5], 2))
    best = max(sorted(dist), key=dist.get)
    print("Fig S4: episode", best, "of", len(dist), "in the cluster, smallest distance", round(float(dist[best]), 2), "rad", {i: round(float(v), 2) for i, v in dist.items()})
    return best


ep = int(os.environ["S3_EP"]) if os.environ.get("S3_EP") else most_different_postures()
rec = {}
step = SMEnv.step


def recorded(self, action):
    o = step(self, action)
    snap = {}
    for name, body in self.b2d_env.sim.bodies.items():
        polys = []
        for f in body.fixtures:
            v = getattr(f.shape, "vertices", None)
            if v is not None:
                polys.append([[round(float(c), 3) for c in body.transform * p] for p in v])
        snap[name] = polys
    rec.setdefault(id(self), []).append(snap)
    return o


SMEnv.step = recorded
root = SWEEP
a = emp2.Agent(root, DS, LAST, ep % 20, 20, 200)
j = ep // 20
assert a.idx[j] == ep and a.n == 18
tr = a.run(raw=True)
tr = tr[tr.episode_id == sorted(tr.episode_id.unique())[j]].reset_index(drop=True)
assert len(rec) == 18
rec = list(rec.values())[j]
gg = tr.groupby("goal_id", sort=True)
nodes = [int(round(g.prototype_x.iat[0]) * side + round(g.prototype_y.iat[0])) for _, g in gg]
off = len(rec) - len(tr)
w = np.load(root / f"parasite_{DS}/simulations/parasite_{DS}/storage/{LAST:06d}/weights.npy", allow_pickle=True)[0]
segs = []
run = np.r_[0, np.cumsum(np.diff(nodes) != 0)]
for k in range(run[-1] + 1):
    n = nodes[int(np.argmax(run == k))]
    g = pd.concat([g for (_, g), r in zip(gg, run) if r == k])
    idx = list(range(g.index[0], g.index[-1] + 1))
    pick = sorted(set(idx[::5] + [idx[-1]]))
    touch = g[[f"s{i}" for i in range(40)]].values.sum(1)
    segs.append({"node": n, "t0": 0, "t1": len(g) - 1, "C": s["C"][n], "G": s["G"][n], "steps": [rec[off + i] for i in pick],
                 "visual": np.round(w["visual"][:, n], 2).tolist(), "touch_steps": int((touch > 0).sum())})
json.dump({"episode": ep, "stored": seqs[ep], "rerun": nodes, "obj": s["obj"][ep], "records": len(rec), "rows": len(tr), "G": s["G"], "segs": segs,
           "clusters": {"seqs": [seqs[i][:3] for i in s["has3"]], "cl": s["cl"]}}, open(f"demo_{DS}.json", "w"), separators=(",", ":"))
