import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

from config import AN, SEEDS

G = AN / "goals"; EPOCHS = [50, 100, 250, 500, 1499]; TOP = 10


def job(a):
    """Goals used for an object that are achieved on at least half of its copies; mismatched: each goal scored on the runs of the other goals used for the object."""
    g, s, e = a
    z = [np.load(G / "out" / f"{g}_{s}_{e:06d}_{k}.npz") for k in range(4)]; q = np.argsort(np.concatenate([x["nodes"] for x in z]))
    A = ((np.concatenate([x["T"] for x in z]) >= 0) & (np.concatenate([x["R"] for x in z]) < TOP))[q]
    obj, free = z[0]["obj_full"], z[0]["free"]; of = obj[z[0]["idx"]]
    R = []
    for o in range(9):
        c = np.where(of == o)[0]; U = np.unique(free[obj == o])
        n = sum(A[x, c, x].mean() >= .5 for x in U)
        R.append((len(U), n, sum(np.mean([A[h, c, x].mean() for h in U if h != x]) >= .5 for x in U) if len(U) > 1 else np.nan))
    R = np.array(R); k = R[:, 0] > 1
    return dict(epoch=e, group=g, seed=s, objects_with_more_goals=int(k.sum()), used=R[k, 0].mean(), goals_on_object=R[k, 1].mean(), goals_on_object0=R[k, 2].mean(), goals_on_object_all=R[:, 1].mean())


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as p:
        D = pd.DataFrame(p.map(job, [(g, s, e) for e in EPOCHS for g in ("agent", "former", "parasite") for s in SEEDS]))
    D.to_csv(G / "res/goals_per_object.csv", index=False); print(D.drop(columns="seed").groupby(["group", "epoch"]).mean().round(3).to_string())
