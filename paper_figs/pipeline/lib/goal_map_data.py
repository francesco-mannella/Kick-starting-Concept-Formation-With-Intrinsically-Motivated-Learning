import os
import numpy as np
import emp2 as m
from config import AN, LAST, map_side

DS = int(os.environ["DEMO_SEED"]); G = AN / "goals"; N = map_side() ** 2
a = m.Agent(G / "ckpt/parasite", DS, LAST, 0, 1, 200); d = a.ds
d["r"] = np.round(d.rot0 / (np.pi / 8)).astype(int)
obj = np.unique([f"{x}_{y:.3f}" for x, y in zip(d.context, d.r.astype(float))], return_inverse=True)[1]
z = np.load(G / f"out/agent_{DS}_{LAST:06d}_0.npz"); assert (z["obj_full"] == obj).all()
np.savez(G / f"map{DS}.npz", free=z["free"], obj=obj, ctx=d.context.values, r=d.r.values, stretch=d.stretch.values, idx=z["idx"])
z = [np.load(G / f"out/agent_{DS}_{LAST:06d}_{k}.npz") for k in range(4)]
q = np.argsort(np.concatenate([x["nodes"] for x in z])); c = lambda k: np.concatenate([x[k] for x in z])[q]
assert (np.sort(np.concatenate([x["nodes"] for x in z])) == np.arange(N)).all()
T, R = c("T") >= 0, c("R"); d = np.arange(N); obj = z[0]["obj_full"][z[0]["idx"]]
ok = T[d, :, d].T; spec = ok & (R[d, :, d].T < N // 10)
by = lambda v: np.stack([v[obj == o].mean(0) for o in range(9)])
np.savez(G / f"succ{DS}.npz", success=by(ok), specific=by(spec), n=np.bincount(obj))
print(np.bincount(obj), "success", by(ok).mean(1).round(2), "specific", by(spec).mean(1).round(2))
