import os
DS = int(os.environ["DEMO_SEED"])
from config import STUDY, SWEEP, AN, OUT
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
cand = [i for i, q in enumerate(seqs) if len(q) == 4]
ep = max(cand, key=lambda i: (len(set(seqs[i])), -i))
if os.environ.get('S3_EP'): ep = int(os.environ['S3_EP'])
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
a = emp2.Agent(root, DS, 1499, ep % 20, 20, 200)
j = ep // 20
assert a.idx[j] == ep and a.n == 18
tr = a.run(raw=True)
tr = tr[tr.episode_id == sorted(tr.episode_id.unique())[j]].reset_index(drop=True)
assert len(rec) == 18
rec = list(rec.values())[j]
gg = tr.groupby("goal_id", sort=True)
nodes = [int(round(g.prototype_x.iat[0]) * 10 + round(g.prototype_y.iat[0])) for _, g in gg]
off = len(rec) - len(tr)
w = np.load(root / f"parasite_{DS}/simulations/parasite_{DS}/storage/001499/weights.npy", allow_pickle=True)[0]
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
