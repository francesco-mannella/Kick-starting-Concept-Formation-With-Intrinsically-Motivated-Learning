"""Supplement table: adjusted Rand index between visual groups and goal regions, against the policy map rotated or mirrored and that of the other replications."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from config import OUT, SEEDS, SWEEP
from ent_stats import visual_groups

grid = np.arange(100).reshape(10, 10)
SYM = [np.rot90(g, r).ravel() for g in (grid, grid[:, ::-1]) for r in range(4)][1:]


def groups(a):
    who, e, s = a
    w = np.load(SWEEP / f"parasite_{s}/simulations/parasite_{s}/storage/{e:06d}" / dict(agent="weights.npy", parasite="weights-parasite.npy")[who], allow_pickle=True)[0]
    return visual_groups(w["visual"])[:100], KMeans(9, n_init=50, random_state=0).fit_predict(w["policy"].T[:100])


if __name__ == "__main__":
    jobs = [(who, e, s) for who in ("agent", "parasite") for e in (50, 250, 1499) for s in SEEDS]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 10))) as p:
        M = dict(zip(jobs, p.map(groups, jobs)))
    pd.DataFrame([dict(who=who, epoch=e, seed=s, ari=ari(C, G), rotated=np.mean([ari(C, G[i]) for i in SYM]),
                       other=np.mean([ari(C, M[who, e, q][1]) for q in SEEDS if q != s])) for (who, e, s), (C, G) in M.items()]).to_csv(OUT / "tables/cg_match.csv", index=False, float_format="%.5f")
