#!/usr/bin/env python
"""Winner-map statistics, node density, map spread over training and flexibility under test noise; writes a sweep entry."""
import json
import sqlite3
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import episode_record as er
from size_effect import cell_labels, decoder, parse_seeds, reference_predictions, sensor_tables

FLEX = ["r5s5", "r10s5", "r15s5", "r22s5", "r5s10", "r5s20"]
EVAL = ["eval_episode_success_rate", "eval_touch_freq", "eval_grasp_rate", "eval_mean_comp", "eval_early_eta2_ctx_excess_s10"]
SMALL_DEV, LARGE_DEV, PERMS = 10.0, 30.0, 999


def ms(values):
    v = np.array([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return [None, None]
    return [round(float(v.mean()), 4), round(float(v.std(ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else 0.0]


def load(out, level, seed, side):
    r = dict(np.load(Path(out, "records", f"{level}_{seed}.npz")))
    r["cell"] = cell_labels(r["ctx"], r["rot0"])
    r["win"] = r["node"][:, 1]
    r["side"] = side
    r["id"] = r["win"] @ [side, 1]
    return r


def usual_nodes(r):
    return np.array([np.bincount(r["id"][r["cell"] == c]).argmax() for c in range(9)])


def grid(ids, side):
    return np.stack([ids // side, ids % side], -1)


def purity(ids, labels):
    return sum(np.bincount(labels[ids == n]).max() for n in np.unique(ids)) / len(ids)


def cv_accuracy(r):
    return float((reference_predictions(r["d"], r["ctx"], r["rot0"]) == r["cell"]).mean())


def topology(r, weights, rng):
    ids, win, ctx = r["id"], r["win"], r["ctx"]
    dist = np.linalg.norm(win[:, None] - win[None], axis=-1)
    pair = ~np.eye(len(ids), dtype=bool)
    rot = r["cell"] % 3
    same_size, same_rot = ctx[:, None] == ctx[None], rot[:, None] == rot[None]
    ratio = lambda lab: dist[pair & (lab[:, None] == lab[None])].mean() / dist[pair & (lab[:, None] != lab[None])].mean()
    observed = ratio(ctx)
    p_ratio = (1 + sum(ratio(rng.permutation(ctx)) <= observed for _ in range(PERMS))) / (PERMS + 1)
    used = np.array([n for n in np.unique(ids) if (ids == n).sum() >= 2])
    rho = p_rho = np.nan
    if len(used) > 3:
        iu = np.triu_indices(len(used), 1)
        wd = np.linalg.norm(weights.T[used][:, None] - weights.T[used][None], axis=-1)
        gd = lambda order: np.linalg.norm(grid(order, r["side"])[:, None] - grid(order, r["side"])[None], axis=-1)[iu]
        rho = stats.spearmanr(wd[iu], gd(used))[0]
        p_rho = (1 + sum(stats.spearmanr(wd[iu], gd(rng.permutation(used)))[0] >= rho for _ in range(PERMS))) / (PERMS + 1)
    return {"n_used": len(used), "ep_gd: same cell": dist[pair & same_size & same_rot].mean(),
            "ep_gd: same size, other rot": dist[same_size & ~same_rot].mean(), "ep_gd: same rot, other size": dist[~same_size & same_rot].mean(),
            "ep_gd: both differ": dist[~same_size & ~same_rot].mean(), "ctx_purity": purity(ids, ctx - 1), "ctx_gd_ratio": observed,
            "ctx_gd_p": p_ratio, "policy_grid_rho": rho, "policy_grid_p": p_rho}


def map_stats(r, wide, topo):
    ids, win = r["id"], r["win"]
    share = np.bincount(ids) / len(ids)
    share = share[share > 0]
    centre = win.mean(0)
    usual = usual_nodes(r)
    switched = wide["id"] != usual[wide["cell"]]
    dev = np.abs(np.degrees(wide["rot"] - wide["rot0"]))
    pos, _, _ = sensor_tables(str(r["obj_set"]))
    on = r["touch"] > 0
    return {"nodes_won": len(share), "entropy_bits": -(share * np.log2(share)).sum(), "spread": np.linalg.norm(win - centre, axis=1).mean(),
            "centroid_offset": np.linalg.norm(centre - (r["side"] - 1) / 2), "rows_span": np.ptp(win[:, 1]) + 1, "cols_span": np.ptp(win[:, 0]) + 1,
            "gd same cell": topo["ep_gd: same cell"], "gd same size": topo["ep_gd: same size, other rot"],
            "gd same rot": topo["ep_gd: same rot, other size"], "gd both differ": topo["ep_gd: both differ"], "n_used": topo["n_used"],
            "size_purity": topo["ctx_purity"], "cell_purity": purity(ids, r["cell"]), "size_cluster_ratio": topo["ctx_gd_ratio"],
            "size_cluster_p": topo["ctx_gd_p"], "policy_grid_rho": topo["policy_grid_rho"], "policy_grid_p": topo["policy_grid_p"],
            "acc_cv": cv_accuracy(r), "touch": on.any((1, 2)).mean(), "tip": on[..., pos >= 1.7].any((1, 2)).mean(),
            "usual_share": (ids == usual[r["cell"]]).mean(), "switch_r22": switched.mean(),
            "switch_small_dev": switched[dev < SMALL_DEV].mean() if (dev < SMALL_DEV).any() else np.nan,
            "switch_large_dev": switched[dev > LARGE_DEV].mean() if (dev > LARGE_DEV).any() else np.nan, "acc_cv_r22": cv_accuracy(wide)}


def within_r2(posture, deviation, cell):
    x, y = posture.copy(), deviation.copy()
    for c in np.unique(cell):
        x[cell == c] -= x[cell == c].mean(0)
        y[cell == c] -= y[cell == c].mean()
    if len(y) < 3 * x.shape[1] or not (y ** 2).sum():
        return np.nan
    fit = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return 1 - ((y - fit) ** 2).sum() / (y ** 2).sum()


def flexibility(base, r):
    usual = usual_nodes(base)
    moved = r["id"] != usual[r["cell"]]
    model = decoder().fit(base["d"].reshape(len(base["d"]), -1), base["cell"])
    chance = 1 / 9
    ref = cv_accuracy(base)
    acc = (model.predict(r["d"].reshape(len(r["d"]), -1)) == r["cell"]).mean()
    posture, stay = r["d"][:, -1], ~moved
    return {"acc_cv": cv_accuracy(r), "transfer": (acc - chance) / (ref - chance) if ref > chance else np.nan, "switch": moved.mean(),
            "switch_dist": np.linalg.norm(r["win"][moved] - grid(usual[r["cell"][moved]], r["side"]), axis=1).mean() if moved.any() else np.nan,
            "n_nodes": len(np.unique(r["id"])),
            "r2_rot_stay": within_r2(posture[stay], (r["rot"] - r["rot0"])[stay], r["cell"][stay]),
            "r2_str_stay": within_r2(posture[stay], r["stretch"][stay], r["cell"][stay])}


def spreads(root, seed):
    rows = {}
    for folder in sorted(er.storage(root, seed).glob("[0-9]*")):
        if not (folder / "main.dump.npy").is_file():
            continue
        c = er.load_main(root, seed, int(folder.name)).controller
        protos = {n: getattr(c, f"stm_{k}").get_weights().T for n, k in (("visual", "v"), ("ssensory", "ss"), ("proprio", "p"))}
        rows[int(folder.name)] = {n: np.linalg.norm(w - w.mean(0), axis=1).mean() for n, w in protos.items()}
    return rows


def database(root, seeds):
    curves, evals = {}, {}
    names = [f"parasite_{s:03d}" for s in seeds]
    con = sqlite3.connect(Path(root, "runs.db"))
    for key in EVAL:
        rows = con.execute(f"SELECT r.name, m.step, m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE m.key = ? "
                           f"AND r.name IN ({','.join('?' * len(names))})", [key, *names]).fetchall()
        steps = sorted({s for _, s, _ in rows})
        curves[key] = dict(x=steps, y=[ms([v for _, s, v in rows if s == t])[0] for t in steps])
        late = [t for t in steps if t >= steps[-1] * 5 / 6]
        evals[key] = ms([np.mean([v for n, s, v in rows if n == name and s in late]) for name in names if any(n == name for n, _, _ in rows)])
    return curves, evals


def figures(folder, sid, name, seeds, base, wide, flex):
    path = lambda f: folder / f"{sid}_{f}.png"
    side = base[seeds[0]]["side"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key in zip(axes, ("acc_cv", "transfer", "switch")):
        ax.errorbar(FLEX, [flex[level][key][0] for level in FLEX], [flex[level][key][1] for level in FLEX], fmt="o-")
        ax.set_title(key)
    fig.suptitle(f"{name}: test noise levels")
    fig.tight_layout()
    fig.savefig(path("fig1_noise_sweep"), dpi=130)
    fig, ax = plt.subplots(figsize=(7, 5))
    actual, decoded = [], []
    for s in seeds:
        r, b = wide[s], base[s]
        model = decoder().fit(b["d"].reshape(len(b["d"]), -1), b["cell"])
        prob = model.predict_proba(r["d"].reshape(len(r["d"]), -1))
        angles = np.unique(np.round(np.degrees(b["rot0"]), 1))
        decoded += list(prob @ angles[model.classes_ % 3])
        actual += list(np.degrees(r["rot"]))
    actual, decoded = np.array(actual), np.array(decoded)
    bins = np.digitize(actual, np.arange(-45, 91, 7.5))
    ax.errorbar([actual[bins == k].mean() for k in np.unique(bins)], [decoded[bins == k].mean() for k in np.unique(bins)],
                [decoded[bins == k].std() / np.sqrt((bins == k).sum()) for k in np.unique(bins)], fmt="o-")
    ax.set(xlabel="actual rotation (deg)", ylabel="decoded rotation, posterior mean (deg)", title=f"{name}: rotation SD 22.5")
    fig.savefig(path("fig2_psychometric"), dpi=130)
    rows, cols = int(np.ceil(len(seeds) / 5)), min(5, len(seeds))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows), squeeze=False)
    for ax, s in zip(axes.flat, seeds):
        for ids, filled in ((base[s]["id"], True), (np.setdiff1d(wide[s]["id"], base[s]["id"]), False)):
            for n in np.unique(ids):
                r = base[s] if filled else wide[s]
                color = ["tab:blue", "tab:orange", "tab:green"][np.bincount(r["ctx"][r["id"] == n] - 1).argmax()]
                ax.scatter(n // side, n % side, s=20 + 2 * (r["id"] == n).sum() if filled else 25, edgecolors=color, facecolors=color if filled else "none")
        ax.set(xlim=(-.5, side - .5), ylim=(side - .5, -.5), aspect="equal", title=f"seed {s}")
    fig.suptitle(f"{name}: winner nodes (filled r5s5, open only at r22s5)")
    fig.tight_layout()
    fig.savefig(path("fig3_winner_maps"), dpi=130)
    density = []
    counts = {s: np.bincount(np.concatenate([base[s]["id"], wide[s]["id"]]), minlength=side * side).reshape(side, side).T for s in seeds}
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax, s in zip(axes.flat, seeds):
        ax.imshow(counts[s] / counts[s].sum(), cmap="YlGnBu", vmin=0, vmax=.2)
        ax.set_title(f"seed {s} ({(counts[s] > 0).sum()} nodes)")
    fig.suptitle(f"{name}: node recruitment over all cells")
    fig.savefig(path("density_all_seeds"), dpi=110)
    density.append(f"f/{sid}_density_all_seeds.png")
    for s in seeds:
        fig, axes = plt.subplots(3, 3, figsize=(9, 9))
        ids = np.concatenate([base[s]["id"], wide[s]["id"]])
        cell = np.concatenate([base[s]["cell"], wide[s]["cell"]])
        for c, (ax, usual) in enumerate(zip(axes.flat, usual_nodes(base[s]))):
            ax.imshow(np.bincount(ids[cell == c], minlength=side * side).reshape(side, side).T / (cell == c).sum(), cmap="YlGnBu", vmin=0)
            ax.add_patch(plt.Rectangle((usual // side - .5, usual % side - .5), 1, 1, fill=False, ec="red"))
            ax.set_title(f"size {'SML'[c // 3]}, rotation {c % 3}")
        fig.suptitle(f"{name}: seed {s}")
        fig.savefig(path(f"density_seed{s}"), dpi=90)
        density.append(f"f/{sid}_density_seed{s}.png")
    plt.close("all")
    return {k: f"f/{sid}_{k}.png" for k in ("fig1_noise_sweep", "fig2_psychometric", "fig3_winner_maps")}, density


def main():
    a = er.common_parser(__doc__).parse_args()
    seeds = parse_seeds(a.seeds)
    er.record_all(a.root, seeds, a.epoch, FLEX + ["lab"], a.out, a.parallel)
    side = int(np.sqrt(er.load_main(a.root, seeds[0], a.epoch).params.internal_size))
    data = {level: {s: load(a.out, level, s, side) for s in seeds} for level in FLEX + ["lab"]}
    base, wide = data["r5s5"], data["r22s5"]
    rng = np.random.default_rng(0)
    topo = {s: topology(base[s], er.load_main(a.root, s, a.epoch).controller.stm_a.get_weights(), rng) for s in seeds}
    per_seed = [dict(seed=s, **map_stats(base[s], wide[s], topo[s])) for s in seeds]
    metrics = [k for k in per_seed[0] if k != "seed"]
    flex_seed = {level: [flexibility(base[s], data[level][s]) for s in seeds] for level in FLEX}
    flex = {level: {k: ms([r[k] for r in rows]) for k in rows[0]} for level, rows in flex_seed.items()}
    cells = []
    angles = np.unique(np.round(np.degrees(base[seeds[0]]["rot0"]), 1))
    for c in range(9):
        pos = {s: sensor_tables(str(base[s]["obj_set"]))[0] for s in seeds}
        m = {s: base[s]["cell"] == c for s in seeds}
        cells.append(dict(cell=f"{'SML'[c // 3]} {angles[c % 3]:g}",
                          touch=np.mean([(base[s]["touch"][m[s]] > 0).any((1, 2)).mean() for s in seeds]),
                          tip=np.mean([(base[s]["touch"][m[s]][..., pos[s] >= 1.7] > 0).any((1, 2)).mean() for s in seeds]),
                          nodes=np.mean([len(np.unique(base[s]["id"][m[s]])) for s in seeds]),
                          usual=np.mean([(base[s]["id"][m[s]] == usual_nodes(base[s])[c]).mean() for s in seeds])))
    curves, evals = database(a.root, seeds)
    tc = {s: spreads(a.root, s) for s in seeds}
    epochs = sorted(set.intersection(*[set(v) for v in tc.values()]))
    maptc = dict(epoch=epochs, **{f"{n}_spread": [float(np.mean([tc[s][e][n] for s in seeds])) for e in epochs] for n in ("visual", "ssensory", "proprio")})
    maptc["proprio_out"] = [None] * len(epochs)
    grasp = [data["lab"][s] for s in seeds]
    from touch_layout import inner_slices

    counts = np.zeros(3, int)
    for r in grasp:
        left, right = inner_slices(str(r["obj_set"]))
        both = ((r["touch"][..., left] > 0).any(-1) & (r["touch"][..., right] > 0).any(-1)).sum(-1) >= 3
        counts += np.bincount(r["ctx"][both] - 1, minlength=3)
    art = Path(a.out, "artifact", "map")
    (art / "f").mkdir(parents=True, exist_ok=True)
    figs, density = figures(art / "f", a.id, a.name, seeds, base, wide, flex)
    entry = dict(id=a.id, name=a.name, seeds=a.seeds, desc=a.desc, bug=False, map={k: ms([r[k] for r in per_seed]) for k in metrics}, p={},
                 per_seed=per_seed, cells=cells, eval_n=len(seeds), eval=evals, curves=curves,
                 grasp=dict(n=counts.tolist(), tot=[int(sum((r["ctx"] == k).sum() for r in grasp)) for k in (1, 2, 3)], files=len(seeds)),
                 maptc=maptc, flex={f"epoch {a.epoch}": [dict(level=level, **flex[level]) for level in FLEX]},
                 topo=[dict(cond=f"epoch {a.epoch}", seed=s, **topo[s]) for s in seeds], figs=figs, density=density)

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), 4) if np.isfinite(x) else None
        return int(x) if isinstance(x, np.integer) else x

    (art / "entry.json").write_text(json.dumps(clean(entry)))
    (art / "metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
