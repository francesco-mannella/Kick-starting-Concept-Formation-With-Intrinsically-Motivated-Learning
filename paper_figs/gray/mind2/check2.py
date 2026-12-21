import os, sqlite3, numpy as np
from scipy.ndimage import binary_dilation

for seed in (100, 101):
    name = f"parasite_{seed:03d}"
    st = f"{name}/simulations/{name}/storage"
    ck = sorted(os.listdir(st))[-1]
    d = np.load(f"{st}/{ck}/data.npy", allow_pickle=True)[0]
    W = np.load(f"{st}/{ck}/weights.npy", allow_pickle=True)[0]["visual"].T
    v = d["v"].reshape(-1, 576)
    obj, arm = v < 0.4, np.abs(v - 0.7) < 0.01
    n = ((v ** 2).sum(1)[:, None] - 2 * v @ W.T + (W ** 2).sum(1)).argmin(1)
    near = np.array([(binary_dilation(o.reshape(24, 24), iterations=2) & a.reshape(24, 24)).any() for o, a in zip(obj, arm)])
    none = ~arm.any(1)
    groups = {}
    for i, o in enumerate(obj):
        groups.setdefault(o.tobytes(), []).append(i)
    diff = pairs = used = 0
    for idx in groups.values():
        idx = np.array(idx)
        a, b = idx[near[idx]], idx[none[idx]]
        if len(a) and len(b):
            used += len(a)
            diff += (n[a][:, None] != n[b][None]).mean() * len(a)
    print(f"seed {seed}: gripper near {near.mean():.3f}, no arm {none.mean():.3f}; same object view, winner differs near vs no arm: {diff / max(used, 1):.3f} ({used} near frames)")
db = sqlite3.connect("runs.db")
keys = [k for k, in db.execute("select distinct key from metrics")]
print("keys", [k for k in keys if any(s in k.lower() for s in ("success", "match", "switch", "goal", "event"))])
for rid, rn in db.execute("select id, name from runs"):
    for k in keys:
        if any(s in k.lower() for s in ("success", "switch", "goal")):
            r = db.execute("select step, value from metrics where run_id=? and key=? order by step", (rid, k)).fetchall()
            if r:
                print(rn, k, "first", r[0], "last50 mean", round(float(np.mean([float(x[1]) for x in r[-50:]])), 3))
