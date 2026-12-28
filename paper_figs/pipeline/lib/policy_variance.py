"""Variance between the 100 policies of agent and parasite: weights, final positions of the movements without an object, and joint angles of the test episodes by node."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import torch
import __main__
from policy_map_glyphs import rollout, Main
from config import AN, OUT, SEEDS, SWEEP

__main__.Main = Main
LAST = 1499


def job(a):
    who, s = a
    torch.set_default_device("cpu"); torch.set_num_threads(1)
    st = SWEEP / f"parasite_{s}/simulations/parasite_{s}/storage/{LAST:06d}"
    main = np.load(st / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb = False
    P = np.load(st / dict(agent="weights.npy", parasite="weights-parasite.npy")[who], allow_pickle=True)[0]["policy"][:, :100]
    end = np.array([np.concatenate([q.mean(0) for _, q in sorted(rollout(main, P[:, j], 4, [50])[50]["polygons"].items())]) for j in range(100)])
    f = np.load(AN / f"emp/first_goal_{dict(agent='agent', parasite='par')[who]}/free_{s}_{LAST:06d}.npz")
    j, n = f["joints"], f["node0"]
    between = sum((n == k).sum() * (j[n == k].mean(0) - j.mean(0)) ** 2 for k in np.unique(n)) / len(j)
    return dict(who=who, seed=s, weights=P.var(1).sum(), final_position=end.var(0).sum(), joints_test=between.sum(-1).mean())


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 10))) as p:
        pd.DataFrame(p.map(job, [(who, s) for who in ("agent", "parasite") for s in SEEDS])).to_csv(OUT / "tables/policy_variance.csv", index=False)
