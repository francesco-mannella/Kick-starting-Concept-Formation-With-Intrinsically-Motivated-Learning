#!/usr/bin/env python
"""Object-size effect on the early arm/gripper movement of a trained run: export, per-seed PCA analysis and report."""
import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROW0 = 51  # row k of the evaluation trajectories is step k + 51
WINDOW = 20  # rows 0-19 = steps 51-70
PER_CELL, SD_ROT_DEG, SD_STRETCH, PERTURB_SEED = 20, 5.0, 0.05, 12345
TERMS = ["size", "rot", "size x rot", "episode(size x rot)", "time", "size x time", "rot x time", "size x rot x time", "episode x time"]
SIZES = "SML"


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds += range(int(lo), int(hi or lo) + 1)
    return seeds


def sensor_tables(obj_set):
    import touch_layout as tl

    prox_in, dist_in = (tl.PROXIMAL_IN, tl.DISTAL_IN) if obj_set == "grasp3s" else (tl.PROXIMAL_IN_T, tl.DISTAL_IN_T)
    pos, distal, inner = np.zeros(40), np.zeros(40, bool), np.zeros(40, bool)
    for base in (0, 34):
        pos[base : base + 3], pos[base + 3 : base + 6] = tl.PROXIMAL_OUT, 1 + np.array(tl.DISTAL_OUT)
        distal[base + 3 : base + 6] = True
    for base in (6, 20):
        n = len(prox_in)
        pos[base : base + n], pos[base + n : base + n + len(dist_in)] = prox_in, 1 + np.array(dist_in)
        inner[base : base + n + len(dist_in)] = True
        distal[base + n : base + n + len(dist_in)] = True
    return pos, distal, inner


def perturbed_dataset(main):
    rs = np.random.RandomState(PERTURB_SEED)
    base, space0, rows, space = main.episode_dataset, main.obj_params_space, [], []
    for _, r in base.iterrows():
        for _ in range(PER_CELL):
            rot = float(r.rotation) + rs.randn() * np.radians(SD_ROT_DEG)
            stretch = float(r.stretch) * (1 + rs.randn() * SD_STRETCH)
            p = dict(space0[int(r.obj_param_index)], rotation_conditions=[rot], stretch_conditions=[stretch])
            rows.append({"index": len(rows), "obj_param_index": len(space), "context": int(r.context), "stretch": stretch, "rotation": rot, "rot0": float(r.rotation)})
            space.append(p)
    return pd.DataFrame(rows), space


def first_touch(tr, ds, obj_set):
    pos, distal, inner = sensor_tables(obj_set)
    cols = [f"s{i}" for i in range(40)]
    out = {k: np.full(len(ds), np.nan) for k in ("touched", "first_row", "pos_mean", "tip", "outer", "both", "dist_only")}
    for ep, g in tr.groupby("episode_id"):
        t = g[cols].values
        hit = np.where((t > 0).any(1))[0]
        out["touched"][ep] = float(len(hit) > 0)
        if len(hit):
            a = t[hit[0]] > 0
            out["first_row"][ep], out["pos_mean"][ep] = hit[0], pos[a].mean()
            out["tip"][ep], out["outer"][ep] = float((pos[a] >= 1.7).any()), float((a & ~inner).any())
            out["both"][ep], out["dist_only"][ep] = float(a[6:20].any() and a[20:34].any()), float(distal[a].all())
    return out


def window_d(tr):
    ids = sorted(tr.episode_id.unique())
    return np.stack([tr[tr.episode_id == e][["d1", "d2", "d3", "d4", "d5"]].values[:WINDOW] for e in ids])


def window_node(tr, grid=10):
    ids = sorted(tr.episode_id.unique())
    return np.stack([np.round(tr[tr.episode_id == e][["prototype_x", "prototype_y"]].values[:WINDOW]).astype(int) @ [grid, 1] for e in ids])


def perturbed_cti(main, controller, epoch, kinds, draws, rng, n_perm=200):
    """CTI of each counterfactual policy kind against the intact policy on the 180 perturbed episodes; evaluation only, main is restored."""
    from early_measures import build_weights, evaluate_matched, node_groups

    saved = main.episode_dataset, main.obj_params_space, getattr(main, "epoch", 0)
    main.episode_dataset, main.obj_params_space = perturbed_dataset(main)
    main.epoch = epoch
    w, state, n, ds = controller.stm_a.get_weights().copy(), controller.rng.get_state(), len(main.episode_dataset), main.episode_dataset
    rows = []
    try:
        tr = evaluate_matched(main, controller, w, n, state)
        d_ref, group = window_d(tr), node_groups(tr, ds, w.shape[1], 2)[0]
        ctx, rot0 = ds.context.values, ds.rot0.values
        rows.append(dict(cond="intact", draw=0, **cell_transfer(d_ref, ctx, rot0, None, n_perm, rng)))
        for kind in kinds:
            for draw in range(1 if kind == "constant_mean" else draws):
                d = window_d(evaluate_matched(main, controller, build_weights(kind, w.T, group, rng), n, state))
                rows.append(dict(cond=kind, draw=draw, **cell_transfer(d_ref, ctx, rot0, d, n_perm, rng)))
    finally:
        controller.rng.set_state(state)
        main.episode_dataset, main.obj_params_space, main.epoch = saved
    return pd.DataFrame(rows)


CTI_KINDS = {"shuffle_all_used": "shuffle", "shuffle_within_context": "within", "swap": "swap", "constant_mean": "constant"}


def cti_metrics(cti):
    out = {}
    for _, r in cti.iterrows():
        if r.cond == "intact":
            out.update(cti_acc_ref=r.acc_ref, cti_mi_ref=r.mi_ref, cti_mi_size_ref=r.mi_size_ref)
        else:
            name = CTI_KINDS[r.cond]
            out.update({f"cti_{name}": r.cti, f"cti_size_{name}": r.size_ret, f"cti_rot_{name}": r.rot_ret,
                        f"cti_mit_{name}": r.mit, f"cti_mit_size_{name}": r.mit_size})
    return out


def export_run(root, run, seed, epoch, out, tag, policy="intact", overrides=None):
    import __main__

    from early_measures import build_weights, evaluate_matched, node_groups
    from policy_stats import load
    from SMMain import Main

    __main__.Main = Main
    name = run.format(seed=seed)
    main, _ = load(f"{root}/{name}/simulations/{name}/storage", epoch, "data.npy")
    main.params.motor_noise, main.epoch = 0.0, epoch
    for k, v in (overrides or {}).items():
        setattr(main.params, k, v)
    main.episode_dataset, main.obj_params_space = perturbed_dataset(main)
    c = main.controller
    w, state, n = c.stm_a.get_weights().copy(), c.rng.get_state(), len(main.episode_dataset)
    tr = evaluate_matched(main, c, w, n, state)
    if policy != "intact":
        group, _ = node_groups(tr, main.episode_dataset, w.shape[1], 2)
        tr = evaluate_matched(main, c, build_weights(policy, w.T, group, np.random.default_rng(0)), n, state)
    ds = main.episode_dataset
    d = window_d(tr)
    ft = first_touch(tr, ds, main.params.obj_set)
    Path(out, "data").mkdir(parents=True, exist_ok=True)
    np.savez(Path(out, "data", f"{tag}_{seed}.npz"), d=d, node=window_node(tr), ctx=ds.context.values, rot0=ds.rot0.values, rot=ds.rotation.values, stretch=ds.stretch.values,
             **{f"ft_{k}": v for k, v in ft.items()})
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    Path(out, "data", f"{tag}_{seed}.json").write_text(json.dumps(dict(tag=tag, seed=seed, run=name, root=str(root), epoch=epoch, code=sha, per_cell=PER_CELL, sd_rot_deg=SD_ROT_DEG, sd_stretch=SD_STRETCH, perturb_seed=PERTURB_SEED, policy=policy, overrides=overrides or {})))
    return d.shape


def pc1(d):
    x = d.reshape(-1, d.shape[-1])
    mu = x.mean(0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    v = vt[0] if vt[0][np.argmax(np.abs(vt[0]))] > 0 else -vt[0]
    return (d - mu) @ v, float(s[0] ** 2 / (s ** 2).sum()), v


def split_episode_axis(a, z, r):
    az, ar, azr = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    for k in np.unique(z):
        az[..., z == k] = a[..., z == k].mean(-1, keepdims=True)
    for k in np.unique(r):
        ar[..., r == k] = a[..., r == k].mean(-1, keepdims=True)
    for k in np.unique(z * 3 + r):
        azr[..., (z * 3 + r) == k] = a[..., (z * 3 + r) == k].mean(-1, keepdims=True)
    azr = azr - az - ar
    return az, ar, azr, a - az - ar - azr


def decompose(y, z, r):
    n_ep, n_t = y.shape
    mu, m_e, m_t = y.mean(), y.mean(1), y.mean(0)
    e_part = split_episode_axis(m_e - mu, z, r)
    et_part = split_episode_axis((y - m_e[:, None] - m_t[None] + mu).T, z, r)
    ss = {"time": n_ep * ((m_t - mu) ** 2).sum()}
    for name, a, b in zip(("size", "rot", "size x rot", "episode(size x rot)"), e_part, et_part):
        ss[name] = n_t * (a ** 2).sum()
        ss[{"size": "size x time", "rot": "rot x time", "size x rot": "size x rot x time", "episode(size x rot)": "episode x time"}[name]] = (b ** 2).sum()
    total = ((y - mu) ** 2).sum()
    return {k: ss[k] / total for k in TERMS}


def analyze_seed(d, ctx, rot0, n_perm, rng):
    z, r = np.asarray(ctx) - 1, np.searchsorted(np.unique(np.round(rot0, 2)), np.round(rot0, 2))
    y, share, v = pc1(d)
    shares = decompose(y, z, r)
    size_share = shares["size"] + shares["size x time"]
    null = []
    for _ in range(n_perm):
        z2 = z.copy()
        for k in np.unique(r):
            idx = np.where(r == k)[0]
            z2[idx] = rng.permutation(z[idx])
        s = decompose(y, z2, r)
        null.append(s["size"] + s["size x time"])
    means = [float(y[z == k].mean()) for k in range(3)]
    return dict(pc1_share=share, **shares, size_total=size_share, p_size=float((np.array(null) >= size_share).mean()), excess=size_share - float(np.mean(null)),
                monotone=int(means[0] < means[1] < means[2] or means[0] > means[1] > means[2]), **{f"mean_{s}": m for s, m in zip(SIZES, means)}, loading=v.tolist())


CONTROL_SUFFIX = r"_(const|shuf|ep0|swap|within|shufall)$"
CELL_CHANCE, SIZE_CHANCE = 1 / 9, 1 / 3


def base_tag(tag):
    return re.sub(CONTROL_SUFFIX, "", tag)


def cell_labels(ctx, rot0):
    return (np.asarray(ctx) - 1) * 3 + np.searchsorted(np.unique(np.round(rot0, 2)), np.round(rot0, 2))


def decoder():
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline

    return make_pipeline(PCA(10), LinearDiscriminantAnalysis())


MI_NULL_PERMS = 100


def mi_bits(true, pred, k):
    table = np.zeros((k, k))
    np.add.at(table, (true, pred), 1)
    p = table / table.sum()
    expected = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / expected[nz])).sum())


def mi_excess(true, pred, k, rng):
    return mi_bits(true, pred, k) - float(np.mean([mi_bits(rng.permutation(true), pred, k) for _ in range(MI_NULL_PERMS)]))


def reference_predictions(d_ref, ctx, rot0, folds=5):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    lab = cell_labels(ctx, rot0)
    return cross_val_predict(decoder(), d_ref.reshape(len(d_ref), -1), lab, cv=StratifiedKFold(folds, shuffle=True, random_state=0))


def per_cell_recall(lab, pred, k=9):
    conf = np.zeros((k, k))
    np.add.at(conf, (lab, pred), 1)
    return conf.diagonal() / conf.sum(1), conf


def cluster_agreement(d, lab, k, rng, n_perm=200):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    x = PCA(10).fit_transform(d.reshape(len(d), -1))
    cl = KMeans(k, n_init=10, random_state=0).fit_predict(x)
    ari, ami = adjusted_rand_score(lab, cl), adjusted_mutual_info_score(lab, cl)
    null = np.array([adjusted_rand_score(rng.permutation(lab), cl) for _ in range(n_perm)])
    return dict(ari=ari, ami=ami, ari_null=float(null.mean()), p_ari=float((null >= ari).mean()))


def cell_transfer(d_ref, ctx, rot0, d_cond=None, n_perm=1000, rng=None, folds=5):
    """Cell Transfer Index: how much of the size x rotation structure of the intact run (d_ref) a condition run (d_cond) keeps.
    A decoder of the 9 size x rotation cells is fitted on the intact run (steps 51-70, d1-d5); intact accuracy is cross-validated,
    the condition is scored with the decoder fitted on all intact episodes. CTI = (acc_cond - 1/9) / (acc_intact - 1/9)."""
    rng = rng or np.random.default_rng(0)
    lab = cell_labels(ctx, rot0)
    x_ref = d_ref.reshape(len(d_ref), -1)
    ref_pred = reference_predictions(d_ref, ctx, rot0, folds)
    acc = lambda p: float((p == lab).mean())
    size_acc = lambda p: float((p // 3 == lab // 3).mean())
    rot_acc = lambda p: float((p % 3 == lab % 3).mean())
    pred = ref_pred if d_cond is None else decoder().fit(x_ref, lab).predict(d_cond.reshape(len(d_cond), -1))
    null = np.array([(pred == rng.permutation(lab)).mean() for _ in range(n_perm)]) if n_perm else np.array([np.nan])
    ref_cell, ref_size, ref_rot = acc(ref_pred), size_acc(ref_pred), rot_acc(ref_pred)
    mi_ref, mi_size_ref = mi_excess(lab, ref_pred, 9, rng), mi_excess(lab // 3, ref_pred // 3, 3, rng)
    mi_cell, mi_size = (mi_ref, mi_size_ref) if d_cond is None else (mi_excess(lab, pred, 9, rng), mi_excess(lab // 3, pred // 3, 3, rng))
    return dict(mi_cell=mi_cell, mi_ref=mi_ref, mit=mi_cell / mi_ref if mi_ref > 0 else np.nan,
                mi_size=mi_size, mi_size_ref=mi_size_ref, mit_size=mi_size / mi_size_ref if mi_size_ref > 0 else np.nan,
                acc_cell=acc(pred), acc_ref=ref_cell, cti=(acc(pred) - CELL_CHANCE) / (ref_cell - CELL_CHANCE) if ref_cell > CELL_CHANCE else np.nan,
                size_ret=(size_acc(pred) - SIZE_CHANCE) / (ref_size - SIZE_CHANCE) if ref_size > SIZE_CHANCE else np.nan,
                rot_ret=(rot_acc(pred) - SIZE_CHANCE) / (ref_rot - SIZE_CHANCE) if ref_rot > SIZE_CHANCE else np.nan,
                p_cell=float((null >= acc(pred)).mean()))


def tag_files(out, tag):
    files = [f for f in Path(out, "data").glob("*.npz") if re.fullmatch(rf"{re.escape(tag)}_\d+\.npz", f.name)]
    return sorted(files, key=lambda f: int(re.search(r"_(\d+)\.npz", f.name).group(1)))


def analyze_tag(out, tag, n_perm=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for f in tag_files(out, tag):
        z = np.load(f)
        seed = int(re.search(r"_(\d+)\.npz", f.name).group(1))
        ref = Path(out, "data", f"{base_tag(tag)}_{seed}.npz")
        cti = dict.fromkeys(("acc_cell", "acc_ref", "cti", "size_ret", "rot_ret", "p_cell", "mi_cell", "mi_ref", "mit", "mi_size", "mi_size_ref", "mit_size"), np.nan)
        if ref.exists():
            r = np.load(ref)
            cti = cell_transfer(r["d"], r["ctx"], r["rot0"], None if ref == f else z["d"], n_perm, rng)
        rows.append(dict(seed=seed, **analyze_seed(z["d"], z["ctx"], z["rot0"], n_perm, rng), **cti))
    df = pd.DataFrame(rows)
    Path(out, "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out, "results", f"{tag}_per_seed.csv"), index=False)
    return df


def tag_results(out, tag):
    return pd.read_csv(Path(out, "results", f"{tag}_per_seed.csv"))


def condition_summary(df):
    n = len(df)
    t = stats.ttest_1samp(df.excess, 0).pvalue if n > 1 else np.nan
    loads = [np.array(json.loads(s) if isinstance(s, str) else s) for s in df.loading]
    cos = np.mean([abs(float(loads[i] @ loads[j])) for i in range(n) for j in range(i + 1, n)]) if n > 1 else np.nan
    sem = lambda x: x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    out = dict(seeds=n, size_mean=df.size_total.mean() * 100, size_sem=sem(df.size_total) * 100, excess_mean=df.excess.mean() * 100, excess_p=t,
               sig=int((df.p_size < .05).sum()), mono=int(df.monotone.sum()), pc1=df.pc1_share.mean() * 100, axis_cos=cos)
    if "cti" in df.columns and df.cti.notna().any():
        c = df.dropna(subset=["cti"])
        out.update(mit=c.mit.mean(), mit_size=c.mit_size.mean(), mi_cell=c.mi_cell.mean(), mi_ref=c.mi_ref.mean(), cti=c.cti.mean(), cti_sem=sem(c.cti), acc_cell=c.acc_cell.mean(), acc_ref=c.acc_ref.mean(), size_ret=c.size_ret.mean(), rot_ret=c.rot_ret.mean(),
                   cti_sig=int((c.p_cell < .05).sum()), cti_n=len(c), cti_p=stats.ttest_1samp(c.cti, 0).pvalue if len(c) > 1 else np.nan,
                   cti_w=stats.wilcoxon(c.acc_ref - c.acc_cell).pvalue if len(c) > 5 and (c.acc_ref != c.acc_cell).any() else np.nan)
    return out


def first_touch_table(out, tag):
    rows = []
    for f in tag_files(out, tag):
        z = np.load(f)
        if "ft_touched" not in z.files:
            continue
        seed = int(re.search(r"_(\d+)\.npz", f.name).group(1))
        for k in (1, 2, 3):
            m = z["ctx"] == k
            row = dict(seed=seed, size=SIZES[k - 1], touched=np.nanmean(z["ft_touched"][m]))
            t = m & (z["ft_touched"] == 1)
            for col in ("first_row", "pos_mean", "tip", "outer", "both", "dist_only"):
                row[col] = np.nanmean(z[f"ft_{col}"][t]) if t.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def fmt_ft(df, col):
    g = df.groupby("size")[col]
    return " / ".join(f"{g.mean()[s]:.2f}" for s in SIZES)


def protocol_lines():
    return ["## Protocol", "",
            f"Each trained run is evaluated without noise on {3 * 3 * PER_CELL} perturbed episodes: 3 object sizes (S, M, L) x 3 nominal rotations x {PER_CELL} episodes, with the rotation perturbed by N(0, {SD_ROT_DEG} deg) and the object stretch by N(0, {SD_STRETCH:.0%}); the same draws (seed {PERTURB_SEED}) in every run. "
            f"The five joint DoF (d1-d5) are taken for steps {ROW0}-{ROW0 + WINDOW - 1}. For each seed a PCA over the five DoF (raw covariance, all episodes and steps) gives PC1 (sign: largest loading positive), one {WINDOW}-step series per episode. "
            "The variance of PC1 is decomposed in a balanced EPISODE(SIZE x ROT) x TS design into size, rotation, size x rotation, episode within cell, time and their interactions with time. "
            "Size effect = size + size x time share. Permutation test: size labels shuffled among episodes of the same rotation; excess = observed share minus the mean null share; across seeds a one-sample t-test of the excess against 0. "
            "Monotone: the mean PC1 of S, M, L is ordered S<M<L or S>M>L. "
            "Cell Transfer Index (CTI): a decoder (PCA 10 + linear discriminant) of the 9 size x rotation cells is fitted on the d1-d5 trajectories of the intact run of the same seed; intact accuracy is 5-fold cross-validated, a control run (constant-mean, shuffled, untrained) is scored with the decoder fitted on all intact episodes; "
            "CTI = (accuracy - 1/9) / (intact accuracy - 1/9). Size and rotation kept use the size and rotation parts of the same predictions (chance 1/3). "
            "The size share of PC1 variance does not separate shuffled from intact policies (shuffling keeps node selection by size), CTI does.", ""]


def per_seed_lines(out, tag):
    res = tag_results(out, tag)
    L = [f"## Per-seed results for {tag}", "", "| seed | CTI | 9-cell accuracy | PC1 share | size share | excess | p | monotone | mean PC1 S / M / L | time | rot | episode within cell |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        cti = f"{r.cti:.2f} | {r.acc_cell:.2f}" if "cti" in r and not np.isnan(r.cti) else "n/a | n/a"
        L.append(f"| {int(r.seed)} | {cti} | {r.pc1_share:.2f} | {r.size_total:.1%} | {r.excess:+.1%} | {r.p_size:.3f} | {'yes' if r.monotone else 'no'} | {r.mean_S:+.2f} / {r.mean_M:+.2f} / {r.mean_L:+.2f} | {r['time']:.1%} | {r['rot']:.1%} | {r['episode(size x rot)']:.1%} |")
    return L + [""]


def cti_lines(out, tags, focus=None):
    L = ["## Cell Transfer Index: size x rotation structure kept from the intact run", "",
         "| condition | seeds | 9-cell accuracy (chance 0.11) | intact cross-validated accuracy | CTI (mean +- s.e.m.) | size kept | rotation kept | MI transfer | MI transfer, size only | seeds above chance (p<.05) | CTI vs 0 t-test p | paired Wilcoxon p (intact vs condition) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        s = condition_summary(tag_results(out, t))
        if "cti" in s:
            L.append(f"| {t}{' (this)' if t == focus else ''} | {s['cti_n']} | {s['acc_cell']:.2f} | {s['acc_ref']:.2f} | {s['cti']:.2f} +- {s['cti_sem']:.2f} | {s['size_ret']:.2f} | {s['rot_ret']:.2f} | {s['mit']:.2f} | {s['mit_size']:.2f} | {s['cti_sig']}/{s['cti_n']} | {s['cti_p']:.3f} | {s['cti_w']:.3f} |")
    return L + ["", "CTI = (accuracy - 1/9) / (intact accuracy - 1/9): 1 = the structure of the intact run of the same seed, 0 = chance. The intact row is 1 by construction (cross-validated).", ""]


def cti_headline(out, tags):
    for t in tags:
        f = Path(out, "results", f"{t}_per_seed.csv")
        s = condition_summary(pd.read_csv(f)) if f.exists() else {}
        print(f"{t:18s}" + (f"CTI {s['cti']:.2f} +- {s['cti_sem']:.2f} (9-cell accuracy {s['acc_cell']:.2f} vs intact {s['acc_ref']:.2f}; size kept {s['size_ret']:.2f}, rotation kept {s['rot_ret']:.2f}; {s['cti_sig']}/{s['cti_n']} seeds above chance)" if "cti" in s else "no CTI data (export with size_effect.py export, then analyze)"))


def comparison_lines(out, tags, focus=None):
    L = cti_lines(out, tags, focus) + ["## Size effect by condition", "",
         "| condition | seeds | PC1 share of the 5-DoF variance | size share (mean +- s.e.m.) | excess over null | t-test p (excess > 0) | seeds with p<.05 | seeds with monotone size order | mean cos between seeds' PC1 axes |", "|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        s = condition_summary(tag_results(out, t))
        L.append(f"| {t}{' (this)' if t == focus else ''} | {s['seeds']} | {s['pc1']:.0f}% | {s['size_mean']:.1f}% +- {s['size_sem']:.1f} | {s['excess_mean']:+.1f}% | {s['excess_p']:.3f} | {s['sig']}/{s['seeds']} | {s['mono']}/{s['seeds']} | {s['axis_cos']:.2f} |")
    L += ["", "Mean variance shares (%) per term:", "", "| condition | " + " | ".join(TERMS) + " |", "|---|" + "---|" * len(TERMS)]
    for t in tags:
        d = tag_results(out, t)
        L.append(f"| {t} | " + " | ".join(f"{d[k].mean() * 100:.1f}" for k in TERMS) + " |")
    L += ["", "## First contact by object size (S / M / L, mean over seeds)", "", "| condition | share of episodes with a touch | first-touch step after onset | position along the finger (0 base, 2 tip) | tip-zone share | outer-face share | both inner faces |", "|---|---|---|---|---|---|---|"]
    for t in tags:
        f = first_touch_table(out, t)
        if len(f):
            L.append(f"| {t} | " + " | ".join(fmt_ft(f, c) for c in ("touched", "first_row", "pos_mean", "tip", "outer", "both")) + " |")
    return L + ["", "Touch share: fraction of the 180 episodes with any sensor active. Position: mean position of the sensors active at the first contact (distal link 1-2). Tip zone: a sensor at position >= 1.7 is active. Other columns are over touched episodes only.", ""]


def data_header(out, tag, title):
    meta = next(iter(sorted(f for f in Path(out, "data").glob("*.json") if re.fullmatch(rf"{re.escape(tag)}_\d+\.json", f.name))), None) if tag else None
    meta = json.loads(meta.read_text()) if meta else {}
    return [f"# {title}", "", f"Generated {date.today()} by `size_effect.py`. Data: `{out}/data/`." + (f" Code {meta.get('code') or 'n/a'}; epoch {meta.get('epoch', 'n/a')}." if tag else ""), ""]


def report_markdown(out, tag, refs):
    return "\n".join(data_header(out, tag, f"Size effect: {tag}") + protocol_lines() + per_seed_lines(out, tag) + comparison_lines(out, [tag] + refs, tag))


def summary_markdown(out):
    tags = sorted({re.sub(r"_\d+\.npz$", "", f.name) for f in Path(out, "data").glob("*.npz")})
    return "\n".join(data_header(out, None, "Size effect: all conditions") + protocol_lines() + comparison_lines(out, tags))


def parse_overrides(items):
    import ast

    return {k: ast.literal_eval(v) for k, _, v in (i.partition("=") for i in items or [])}


def do_export(a):
    for s in parse_seeds(a.seeds):
        print(a.tag, s, export_run(a.root, a.run, s, a.epoch, a.out, a.tag, a.policy, parse_overrides(a.set)), flush=True)


def do_analyze(a):
    for t in a.tags or sorted({re.sub(r"_\d+\.npz$", "", f.name) for f in Path(a.out, "data").glob("*.npz")}):
        df = analyze_tag(a.out, t, a.perms)
        print(t, {k: round(v, 3) if isinstance(v, float) else v for k, v in condition_summary(df).items()})


def do_report(a):
    tags = sorted({re.sub(r"_\d+\.npz$", "", f.name) for f in Path(a.out, "data").glob("*.npz")})
    refs = a.refs if a.refs is not None else [t for t in tags if t != a.tag]
    text = report_markdown(a.out, a.tag, refs)
    path = Path(a.file or Path(a.out, "reports", f"{a.tag}.md"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(path)


def do_summary(a):
    path = Path(a.file or Path(a.out, "reports", "summary.md"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary_markdown(a.out))
    print(path)


def parse_arguments():
    p = argparse.ArgumentParser(description="Object-size effect analysis")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="evaluate trained runs on the perturbed episode set")
    r = sub.add_parser("run", help="export, analyze and report one condition")
    for q in (e, r):
        q.add_argument("--root", required=True)
        q.add_argument("--run", required=True, help="run folder name with {seed}, e.g. parasite_{seed}")
        q.add_argument("--seeds", required=True)
        q.add_argument("--epoch", type=int, required=True)
        q.add_argument("--tag", required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override run parameters at evaluation (control)")
        q.add_argument("--policy", default="intact", choices=["intact", "constant_mean", "swap", "shuffle_all_used", "shuffle_within_context"], help="replace the policies of the used nodes (control)")
    an = sub.add_parser("analyze", help="per-seed PCA analysis of exported tags")
    an.add_argument("--out", required=True)
    an.add_argument("--tags", nargs="*")
    rp = sub.add_parser("report", help="markdown report of a tag against the others")
    rp.add_argument("--out", required=True)
    rp.add_argument("--tag", required=True)
    rp.add_argument("--refs", nargs="*")
    rp.add_argument("--file")
    sm = sub.add_parser("summary", help="markdown summary of all exported conditions")
    sm.add_argument("--out", required=True)
    sm.add_argument("--file")
    for q in (an, r):
        q.add_argument("--perms", type=int, default=1000)
    r.add_argument("--refs", nargs="*")
    r.add_argument("--file")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    if args.command == "export":
        do_export(args)
    elif args.command == "analyze":
        do_analyze(args)
    elif args.command == "report":
        do_report(args)
    elif args.command == "summary":
        do_summary(args)
    else:
        do_export(args)
        args.tags = [args.tag]
        do_analyze(args)
        do_report(args)
