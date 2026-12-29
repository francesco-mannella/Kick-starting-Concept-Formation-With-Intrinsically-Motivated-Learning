#!/usr/bin/env python
"""Fingertip paths by object size and the steps at which the sizes separate; writes a sweep entry for the artifact."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import episode_record as er
from size_effect import parse_seeds

MIN_TOUCH, PERMS, SIZE_COLORS = 60, 2000, ["#eb6834", "#2a78d6", "#1baf7a"]
PAIRS = {"all": (0, 1, 2), "S-M": (0, 1), "S-L": (0, 2), "M-L": (1, 2)}
J = {"j1": (.876, .897), "j2": (.871, 6.764), "j3": (.871, 12.602), "c11": (1.406, 18.489), "c12": (1.406, 21.470),
     "c21": (.332, 18.489), "c22": (.332, 21.443), "t1": (1.406, 24.401), "t2": (.332, 24.401)}


def chain(joints):
    """Points (..., 9, 2) from joint angles in simulator order: j1, j2, wrist, then base, middle and tip of the left and right finger."""
    th = joints[..., [0, 1, 2, 3, 6, 5, 4]]

    def turn(v, a):
        return np.stack([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]], -1)

    def link(a, b):
        return np.subtract(J[b], J[a])

    a1, a2 = th[..., 0], th[..., 0] + th[..., 1]
    a3 = a2 + th[..., 2]
    j2 = np.array(J["j1"]) + turn(link("j1", "j2"), a1)
    wrist = j2 + turn(link("j2", "j3"), a2)
    out = [np.broadcast_to(J["j1"], wrist.shape), j2, wrist]
    for base, mid, tip, i in (("c21", "c22", "t2", 5), ("c11", "c12", "t1", 3)):
        b = a3 + th[..., i]
        out.append(wrist + turn(link("j3", base), a3))
        out.append(out[-1] + turn(link(base, mid), b))
        out.append(out[-1] + turn(link(mid, tip), b + th[..., i + 1]))
    return np.stack(out, -2)


def tips(joints):
    """Left and right fingertip positions (..., 2, 2); same geometry as the layout lab."""
    return chain(joints)[..., [5, 8], :]


def separation(x, size, seed, groups, rng):
    """Per-step permutation p of the pseudo-F between size groups, sizes shuffled within seed."""
    keep = np.isin(size, groups)
    x, size, seed = x[keep], size[keep], seed[keep]
    if len(groups) > len(np.unique(size)):
        return np.ones(x.shape[1])
    total = ((x - x.mean(0)) ** 2).sum((0, 2))

    def stat(labels):
        onehot = (labels[:, None] == np.array(groups)[None]).astype(float)
        n = onehot.sum(0)
        means = np.einsum("ng,ntd->gtd", onehot, x) / n[:, None, None]
        between = (n[:, None] * ((means - x.mean(0)) ** 2).sum(-1)).sum(0)
        return between / np.maximum(total - between, 1e-12)

    observed, hits = stat(size), 0
    blocks = [np.where(seed == s)[0] for s in np.unique(seed)]
    for _ in range(PERMS):
        shuffled = size.copy()
        for idx in blocks:
            shuffled[idx] = rng.permutation(size[idx])
        hits = hits + (stat(shuffled) >= observed - 1e-12)
    return (hits + 1) / (PERMS + 1)


def fdr(p):
    order = np.argsort(p)
    ok = np.where(p[order] <= 0.05 * np.arange(1, len(p) + 1) / len(p))[0]
    sig = np.zeros(len(p), bool)
    if len(ok):
        sig[order[: ok[-1] + 1]] = True
    return sig


def paths_axis(ax, pos, size):
    for k, color in enumerate(SIZE_COLORS):
        sel = pos[size == k]
        if not len(sel):
            continue
        mean, sem = sel.mean(0), sel.std(0) / np.sqrt(len(sel))
        for side, style in ((0, "--"), (1, "-")):
            m = mean[:, side]
            ax.scatter(*m.T, s=(np.linalg.norm(sem[:, side], axis=-1) * 40) ** 2, color=color, alpha=.2, lw=0)
            ax.plot(*m.T, style, color=color, lw=2.5, label=f"{('triangle', 'disc', 'square')[k]} (n={len(sel)})" if side else None)
            ax.plot(*m[0], "s", mfc="white", color=color)
            ax.plot(*m[10::10].T, "o", color=color, ms=4)
    ax.set_aspect("equal", "datalim")
    ax.legend(title="dashed: left tip")


def onsets(pos, size, seed, rng):
    out, sig = {}, {}
    for side, name in enumerate("LR"):
        out[name], sig[name] = {}, {}
        for pair, groups in PAIRS.items():
            s = fdr(separation(pos[:, 1:, side], size, seed, groups, rng))
            out[name][pair] = int(er.STEPS[1 + np.argmax(s)]) if s.any() else None
            sig[name][pair] = s
    return out, sig


def figure(path, title, pos, size, sig=None, stop=100):
    fig, axes = plt.subplots(1, 2 if sig else 1, figsize=(13 if sig else 7, 6), squeeze=False)
    paths_axis(axes[0, 0], pos, size)
    if sig:
        ax = axes[0, 1]
        rows = [(f"{side} {pair}", sig[side][pair][: stop - 50]) for side in "LR" for pair in PAIRS]
        ax.imshow(np.array([r[1] for r in rows]), aspect="auto", cmap="Greys", vmin=0, vmax=1, extent=(50.5, stop + .5, len(rows), 0))
        ax.set_yticks(np.arange(len(rows)) + .5, [r[0] for r in rows])
        ax.set_xlabel("step")
        ax.set_title("steps with a significant size difference")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    a = er.common_parser(__doc__).parse_args()
    seeds = parse_seeds(a.seeds)
    er.record_all(a.root, seeds, a.epoch, ["lab"], a.out, a.parallel)
    data = [dict(np.load(Path(a.out, "records", f"lab_{s}.npz"))) for s in seeds]
    pos = np.concatenate([tips(d["joints"]) for d in data])
    size = np.concatenate([d["ctx"] - 1 for d in data])
    rot = np.concatenate([np.round(np.degrees(d["rot0"]), 1) for d in data])
    seed = np.concatenate([np.full(len(d["ctx"]), s) for s, d in zip(seeds, data)])
    keep = np.concatenate([(d["touch"] > 0).any(-1).sum(-1) for d in data]) >= MIN_TOUCH
    entry = dict(id=a.id, name=a.name, seeds=a.seeds, desc=a.desc, bug=False,
                 tc60=[int((keep & (size == k)).sum()) for k in range(3)], all=[int((size == k).sum()) for k in range(3)], onset={}, figs={})
    figs = Path(a.out, "artifact", "tip", "f")
    figs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rotations = {"merged": keep, **{f"rot{r:g}".replace(".", ""): keep & (rot == r) for r in np.unique(rot)}}
    for group, sel in rotations.items():
        if not sel.any():
            continue
        for stop in (70, 100):
            window = pos[sel][:, : stop - 49]
            onset, sig = onsets(window, size[sel], seed[sel], rng)
            key = f"{group}_50_{stop}"
            entry["onset"][key] = onset
            entry["figs"][key] = f"f/{a.id}_{key}.png"
            figure(figs / f"{a.id}_{key}.png", f"{a.name}: {group}, steps 50-{stop}", window, size[sel], sig, stop)
    for s in seeds:
        sel = keep & (seed == s)
        if sel.any():
            entry["figs"][f"s{s}"] = f"f/{a.id}_s{s}.png"
            figure(figs / f"{a.id}_s{s}.png", f"seed {s}, steps 50-70", pos[sel][:, :21], size[sel])
    (figs.parent / "entry.json").write_text(json.dumps(entry))


if __name__ == "__main__":
    main()
