import sys, glob, os, sqlite3, numpy as np

root = sys.argv[1]
for seed in sys.argv[2:]:
    name = f"parasite_{int(seed):03d}"
    st = f"{root}/{name}/simulations/{name}/storage"
    ck = sorted(os.listdir(st))[-1]
    d = np.load(f"{st}/{ck}/data.npy", allow_pickle=True)[0]
    W = np.load(f"{st}/{ck}/weights.npy", allow_pickle=True)[0]["visual"].T
    v = d["v"].reshape(-1, 576)
    obj = v < 0.4
    arm = np.abs(v - 0.7) < 0.01
    o, a = obj.any(1), arm.any(1)
    bmu = lambda x: ((x[:, None] - W[None]) ** 2).sum(2).argmin(1)
    n = bmu(v)
    print(f"seed {seed} epoch {int(ck)} frames {len(v)}: object only {np.mean(o & ~a):.3f} arm only {np.mean(~o & a):.3f} both {np.mean(o & a):.3f} neither {np.mean(~o & ~a):.3f}")
    both = o & a
    if both.any():
        x = v[both]
        erased = np.where(arm[both], 1.0, x)
        n2 = bmu(erased)
        xy = lambda k: np.stack([k % 10, k // 10], 1)
        dist = np.linalg.norm(xy(n[both]) - xy(n2), axis=1)
        print(f"  arm erased from 'both' frames: winner changes in {np.mean(n[both] != n2):.3f} of {both.sum()}, grid distance {dist.mean():.2f}")
        print(f"  mean arm pixels {arm[both].sum(1).mean():.1f}, object pixels {obj[both].sum(1).mean():.1f}")
    print(f"  distinct winners: all {len(np.unique(n))}, object-only {len(np.unique(n[o & ~a]))}, both {len(np.unique(n[both]))}")
db = sqlite3.connect(f"{root}/runs.db")
for t, in db.execute("select name from sqlite_master where type='table'"):
    print(t, [c[1] for c in db.execute(f"pragma table_info({t})")])
