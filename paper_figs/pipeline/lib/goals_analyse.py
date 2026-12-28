import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

from config import AN, SEEDS

S = AN / "goals"; EPOCH = int(sys.argv[1]); TOP = int(os.environ.get("TOP", 10)); PCT = float(os.environ.get("PCT", 95)); NPERM = 50
RES = Path(os.environ.get("RES", S / "res"))


def load(g, s):
    z = [np.load(S / "out" / f"{g}_{s}_{EPOCH:06d}_{k}.npz") for k in range(4)]
    q = np.argsort(np.concatenate([x["nodes"] for x in z]))
    cat = lambda k: np.concatenate([x[k] for x in z])[q]
    return cat("J").astype(float), cat("E"), cat("T") >= 0, cat("R"), z[0]["free"], z[0]["obj_full"], z[0]["idx"]


def flexible(P, used):
    """Fraction of copies with at least one flexible pair among all goals and among used goals, and fraction of used pairs that are flexible."""
    iu = np.triu_indices(100, 1); X = P[:, iu[0], iu[1]]; U = used[:, iu[0]] & used[:, iu[1]]
    has = U.any(1)
    return X.any(1).mean(), X.mean(), (X & U).any(1).mean(), ((X & U).sum(1)[has] / U.sum(1)[has]).mean()


def job(a):
    g, s = a
    J, E, T, R, free, obj_full, idx = load(g, s)
    obj, n = obj_full[idx], len(idx)
    X = (J - J.mean((0, 1, 2))) / np.maximum(J.std((0, 1, 2)), 1e-6)
    X = X.reshape(100, n, -1) / np.sqrt(X.shape[2] * X.shape[3])
    spread = np.zeros((100, 9))
    for o in range(9):
        Y = X[:, obj == o]; d = np.sqrt(((Y[:, :, None] - Y[:, None]) ** 2).sum(-1)); i = np.triu_indices(Y.shape[1], 1)
        spread[:, o] = np.percentile(d[:, i[0], i[1]], PCT, axis=1)
    use = np.stack([np.bincount(free[obj_full == o], minlength=100) for o in range(9)]) / 40
    used = use[obj] > 0
    ever = np.broadcast_to(use.sum(0) > 0, used.shape)
    diag = np.arange(100)
    ok = T[diag, :, diag].T; spec = ok & (R[diag, :, diag].T < TOP)      # copy x goal
    D = np.stack([np.sqrt(np.maximum(((X[:, None, j] - X[None, :, j]) ** 2).sum(-1), 0)) for j in range(n)])
    lim = np.maximum(spread.T[obj][:, :, None], spread.T[obj][:, None]); mov = D > lim; eff = E.T[:, :, None] != E.T[:, None]
    pair = lambda v: v[:, :, None] & v[:, None]
    obs = flexible(pair(spec) & mov & eff, used); nomove = flexible(pair(spec) & eff, used); noeff = flexible(pair(spec) & mov, used)
    rng = np.random.default_rng(s); null = []
    J_ = np.arange(n)[:, None]
    def within():
        q = np.tile(diag, (n, 1))
        for j in range(n): k = np.where(used[j])[0]; q[j, k] = rng.permutation(k)
        return q
    strict = []
    for it in range(2 * NPERM):
        q = np.stack([rng.permutation(100) for _ in range(n)]) if it < NPERM else within()  # goal g receives the outcome of run q[j, g]
        sp = T[q, J_, diag[None]] & (R[q, J_, diag[None]] < TOP)
        # movement threshold follows the run that produced the movement
        lq = np.take_along_axis(spread.T[obj], q, 1); mq = D[J_[:, :, None], q[:, :, None], q[:, None]] > np.maximum(lq[:, :, None], lq[:, None])
        eq = np.take_along_axis(E.T, q, 1); (null if it < NPERM else strict).append(flexible(pair(sp) & mq & (eq[:, :, None] != eq[:, None]), used))
    off = ~np.eye(100, dtype=bool)
    Tn = np.stack([T[off[:, k], :, k].mean(0) for k in range(100)], 1); Rn = np.stack([(T & (R < TOP))[off[:, k], :, k].mean(0) for k in range(100)], 1)
    w = use[obj]; other = used & ~np.eye(100, dtype=bool)[free[idx]]
    m = lambda v, k: float(v[k].mean()) if k.any() else np.nan
    own = np.eye(100, dtype=bool)[free[idx]]
    r = dict(group=g, seed=s, free_goals=int((use.sum(0) > 0).sum()), goals_per_object=(use > 0).sum(1).mean())
    alt = np.array([[np.delete(np.where(used[j])[0], np.searchsorted(np.where(used[j])[0], g)) if used[j, g] else np.zeros(0, int) for g in range(100)] for j in range(n)], dtype=object)
    Tu = np.array([[T[alt[j, g], j, g].mean() if len(alt[j, g]) else np.nan for g in range(100)] for j in range(n)])
    Ru = np.array([[(T & (R < TOP))[alt[j, g], j, g].mean() if len(alt[j, g]) else np.nan for g in range(100)] for j in range(n)])
    for nm, k in dict(own=own, other_used=other).items():
        k = k & np.isfinite(Tu); r.update({f"success1_{nm}": m(Tu, k), f"specific1_{nm}": m(Ru, k), f"success_m_{nm}": m(ok, k), f"specific_m_{nm}": m(spec, k)})
    for nm, k in dict(own=own, other_used=other, unused_here=ever & ~used, never_used=~ever, all=np.ones_like(used)).items():
        r.update({f"success_{nm}": m(ok, k), f"success0_{nm}": m(Tn, k), f"specific_{nm}": m(spec, k), f"specific0_{nm}": m(Rn, k)})
    for k, nm in enumerate(("copies_all", "pairs_all", "copies_used", "pairs_used")):
        r.update({f"flex_{nm}": obs[k], f"flex0_{nm}": np.mean([x[k] for x in null]), f"flex1_{nm}": np.mean([x[k] for x in strict]), f"flex_noeffect_{nm}": noeff[k], f"flex_nomove_{nm}": nomove[k]})
    byobj = np.stack([spec[obj == o].mean(0) for o in range(9)])          # object x goal
    b0 = np.stack([Rn[obj == o].mean(0) for o in range(9)])
    ev = use.sum(0) > 0
    r.update(objects_per_goal=(byobj[:, ev] >= .5).sum(0).mean(), objects_per_goal0=(b0[:, ev] >= .5).sum(0).mean())
    okobj = np.stack([ok[obj == o].mean(0) for o in range(9)])
    for nm, v in (("success", okobj), ("specific", byobj)):
        r[f"select_{nm}"] = (use * v).sum(1).mean()
        r[f"select0_{nm}"] = np.mean([(use * v[rng.permutation(9)]).sum(1).mean() for _ in range(200)])
    for e in range(4): r[f"effect{e}"] = (E == e).mean()
    r["moves_different_pairs"] = mov[:, off].mean(); r["effects_different_pairs"] = eff[:, off].mean()
    return r


if __name__ == "__main__":
    groups = sys.argv[2].split(",")
    with ProcessPoolExecutor(int(sys.argv[3])) as p:
        R = pd.DataFrame(list(p.map(job, [(g, s) for g in groups for s in SEEDS])))
    RES.mkdir(parents=True, exist_ok=True); R.insert(0, "epoch", EPOCH); R.to_csv(RES / f"{EPOCH:06d}_{TOP}_{PCT:g}.csv", index=False); print(EPOCH, TOP, PCT, len(R), flush=True)
