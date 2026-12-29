#!/usr/bin/env python
"""Behaviour clusters and what they encode, from saved recordings only; writes a sweep entry for the artifact."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import behaviour_affordance as ba
import episode_record as er
from size_effect import cell_labels, parse_seeds
from tip_kinematics import chain

FIRST = 50


def unit(a):
    return (a - a.mean(0)) / max(np.sqrt(a.var(0).sum()), 1e-9)


def load(source, args, seed):
    """Joints (episodes, steps, 5) from step 50, touch aligned to them or None, and the object parameters."""
    if source == "lab":
        eps = json.loads(Path(args.root, f"{args.lab}_{seed}.json").read_text())["eps"]
        column = lambda key: np.array([e[key] for e in eps])
        th = column("th")[:, : args.last - FIRST + 1]
        return dict(joints=th[:, :, :5], full=th, touch=None, ctx=column("ctx"),
                    rot=column("rot"), rot0=column("rot0"), stretch=column("str"))
    if source == "records":
        z = np.load(Path(args.out, "records", f"r5s5_{seed}.npz"))
        full, touch = z["joints"], z["touch"]
        joints = full[:, :, :5]
    else:
        z = np.load(Path(args.root, f"aff_{seed}.npz"))
        # record step t holds the touch the recordings store one step later
        joints, touch = z["joints"][:, FIRST - 1 : args.last], z["touch"][:, FIRST : args.last + 1]
        # aff recordings lack the last two finger joints, needed to draw the gripper
        full = np.load(Path(args.out, "records", f"r5s5_{seed}.npz"))["joints"][:, : args.last - FIRST + 1]
        assert np.allclose(full[:, :, :5], joints), "gripper joints come from other episodes"
    return dict(joints=joints, full=full, touch=touch, **{k: z[k] for k in ("ctx", "rot", "rot0", "stretch")})


def before_input(args, seed, d):
    """Visual input and eye position at the last step before action; they depend on the seed, not on training."""
    inputs = args.inputs or (args.root if args.source == "aff" else None)
    path = Path(inputs or "", f"aff_{seed}.npz")
    if args.source == "lab" or not inputs or not path.exists():
        return None
    z = np.load(path)
    assert np.allclose(z["rot"], d["rot"]) and np.allclose(z["stretch"], d["stretch"]), "inputs come from other episodes"
    return np.c_[unit(z["visual"]), unit(z["eye"])]


def figure(d, labels, k, path):
    size = np.asarray(d["ctx"]) - 1
    rot = np.unique(np.round(d["rot0"], 2), return_inverse=True)[1]
    joints, per_cell = d["joints"], len(labels) // 9
    points = chain(d["full"])
    low, high = points.reshape(-1, 9, 2).min((0, 1)) - 1, points.reshape(-1, 9, 2).max((0, 1)) + 1
    order = np.argsort(-np.bincount(labels, minlength=k))
    rows = int(np.ceil(k / 4))
    fig = plt.figure(figsize=(11, 6.6 * rows + 0.4), layout="constrained")
    grid = fig.subfigures(rows, 4, squeeze=False)
    t = np.arange(joints.shape[1]) + FIRST
    for col, c in enumerate(order):
        m = labels == c
        top, middle, bottom = grid[col // 4, col % 4].subplots(3, 1, height_ratios=(1.1, 1.3, 1))
        for j in range(joints.shape[2]):
            top.plot(t, joints[m, :, j].mean(0), label=f"joint {j + 1}")
        top.set_ylim(-2.3, 2.3)
        top.set_title(f"type {col + 1}: {m.sum()} episodes", fontsize=10)
        top.tick_params(labelsize=7)
        if col == 0:
            top.legend(fontsize=6, ncol=2)
            top.set_ylabel("joint angle (rad)", fontsize=8)
        trajectory(middle, points[m].mean(0), col == 0)
        middle.set_xlim(low[0], high[0])
        middle.set_ylim(low[1], high[1])
        comp = np.array([[np.sum(m & (size == s) & (rot == r)) for r in range(3)] for s in range(3)])
        bottom.imshow(comp, vmin=0, vmax=per_cell, cmap="Blues", aspect="auto")
        for s in range(3):
            for r in range(3):
                bottom.text(r, s, comp[s, r], ha="center", va="center", fontsize=8,
                            color="white" if comp[s, r] > per_cell / 2 else "black")
        bottom.set_xticks(range(3), ["0", "22.5", "45"])
        bottom.set_yticks(range(3), ["triangle", "disc", "square"])
        bottom.tick_params(labelsize=7)
        bottom.set_xlabel("rotation (deg; triangle: +112.5)", fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def trajectory(ax, mean, legend):
    """Fingertip paths of the mean episode (steps, 9, 2), with the arm drawn at the first and last step."""
    for step, color in ((0, "0.75"), (-1, "0.25")):
        p = mean[step]
        for line in ([0, 1, 2], [2, 3, 4, 5], [2, 6, 7, 8]):
            ax.plot(*p[line].T, color=color, lw=1.5, zorder=1)
    for i, style, color, name in ((5, "--", "#eb6834", "left tip"), (8, "-", "#2a78d6", "right tip")):
        path = mean[:, i]
        ax.plot(*path.T, style, color=color, lw=2, label=name)
        ax.plot(*path[0], "s", mfc="white", color=color, ms=5)
        ax.plot(*path[10::10].T, "o", color=color, ms=3)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    if legend:
        ax.legend(fontsize=6)


def score(args, seed, fig_path):
    d = load(args.source, args, seed)
    x = ba.behaviour_features(d["joints"])
    k, sil = ba.choose_k(x)
    labels = ba.kmeans(x, k).labels_
    cell = cell_labels(d["ctx"], d["rot0"])
    onehot = np.eye(9)[cell]
    deviation = np.c_[unit((d["rot"] - d["rot0"])[:, None]), unit(d["stretch"][:, None])]
    predictors = {"before": before_input(args, seed, d),
                  "touch": None if d["touch"] is None else ba.touch_profile(d["touch"], 1),
                  "cell": onehot, "cell_dev": np.c_[onehot, deviation], "size": np.eye(3)[np.asarray(d["ctx"]) - 1],
                  "rotation": d["rot"][:, None], "stretch": d["stretch"][:, None]}
    row = {"k": k, "silhouette": float(sil[k]), "stability": ba.stability(x, k)}
    row.update({f"info_{n}": None if p is None else ba.information(p, labels) for n, p in predictors.items()})
    row.update(ba.composition(labels, cell, k))
    row["by_k"] = {key: [] for key in ("info_before", "info_touch", "info_cell", "stability", "cluster_cell_purity")}
    for j in ba.KS:
        at = ba.kmeans(x, j).labels_
        for n in ("before", "touch", "cell"):
            row["by_k"][f"info_{n}"].append(None if predictors[n] is None else ba.information(predictors[n], at))
        row["by_k"]["stability"].append(ba.stability(x, j))
        row["by_k"]["cluster_cell_purity"].append(ba.composition(at, cell, j)["cluster_cell_purity"])
    if fig_path:
        figure(d, labels, k, fig_path)
    return row


def main():
    p = er.common_parser(__doc__)
    p.add_argument("--source", choices=("records", "aff", "lab"), default="records")
    p.add_argument("--lab", help="Layout Lab id of the trajectory files in --root")
    p.add_argument("--inputs", help="Folder with aff_<seed>.npz holding the input before action")
    p.add_argument("--meta", help="Sweep gallery data.json, for date, sigma, maps and bug flag")
    p.add_argument("--date", help="Training date of the sweep (overrides --meta)")
    p.add_argument("--sigma", type=float, help="Internal sigma of the sweep (overrides --meta)")
    p.add_argument("--maps", help="Sensory map update of the sweep, e.g. 'adam' or 'ema 1' (overrides --meta)")
    p.add_argument("--last", type=int, default=150, help="Last step of the behaviour window")
    args = p.parse_args()
    seeds = parse_seeds(args.seeds)
    out = Path(args.out, "artifact", "aff")
    (out / "f").mkdir(parents=True, exist_ok=True)
    figs = {f"s{s}": f"f/{args.id}_s{s}.png" for s in seeds}
    with ProcessPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(score, [args] * len(seeds), seeds, [out / figs[f"s{s}"] for s in seeds]))

    def spread(values):
        v = np.array([x for x in values if x is not None], float)
        return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))] if len(v) == len(rows) else None

    by_k = [r.pop("by_k") for r in rows]
    scores = {key: spread([r[key] for r in rows]) for key in rows[0]}
    at_k = {str(j): {key: spread([b[key][i] for b in by_k]) for key in by_k[0]} for i, j in enumerate(ba.KS)}
    meta = {}
    if args.meta:
        sweeps = json.loads(Path(args.meta).read_text())["sweeps"]
        meta = next(s for s in sweeps if s["id"] == args.id)
    entry = dict(id=args.id, name=args.name, desc=args.desc, seeds=args.seeds, seed=seeds[0], reduced=args.source == "lab",
                 episodes=len(load(args.source, args, seeds[0])["ctx"]), last=args.last,
                 date=args.date or meta.get("date"), sigma=args.sigma if args.sigma is not None else meta.get("sigma"),
                 maps=args.maps or meta.get("maps"), bug=meta.get("bug", False),
                 scores=scores, at_k=at_k, per_seed=[dict(seed=s, **r) for s, r in zip(seeds, rows)], figs=figs)
    (out / "entry.json").write_text(json.dumps(entry))
    for key, value in scores.items():
        print(f"{key:<22}" + ("      -" if value is None else f"{value[0]:9.3f} +- {value[1]:.3f}"))


if __name__ == "__main__":
    main()
