import sys, numpy as np
from pathlib import Path
import emp2_par as m
root, seed, epoch, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
a = m.Agent(root, seed, epoch, 0, 1, 150)
tr = a.run(raw=True)
first = tr[tr.goal_id == tr.groupby("episode_id").goal_id.transform("first")]
e, p, n = a.outcomes(first)
f = out / f"free_{seed}_{epoch:06d}.npz"; t = out / f"tmp_{seed}_{epoch:06d}.npz"
np.savez_compressed(t, idx=a.idx, e_free=e, p_free=p.astype(np.float32), node0=n, joints=tr[m.D].values.reshape(a.n, -1, 5).astype(np.float32), ctx=a.ds.context.values, rot0=a.ds.rot0.values); t.rename(f)
print("FREE DONE")
