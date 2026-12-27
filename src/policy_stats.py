#!/usr/bin/env python
import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_mutual_info_score, mutual_info_score
from sklearn.model_selection import GroupKFold, cross_val_score

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from SMMain import Main  # noqa: E402  (pickled dumps look up Main in __main__)
from early_measures import early_eta2, early_rows, eta2, node_groups, node_postures, paired_early  # noqa: E402
from touch_layout import inner_slices  # noqa: E402

_ = Main


def parse_epochs(spec):
    epochs = []
    for part in spec.split(","):
        if ":" in part:
            start, stop, step = (int(x) for x in part.split(":"))
            epochs += list(range(start, stop, step))
        else:
            epochs.append(int(part))
    return epochs


def load(storage, epoch, data_name):
    folder = Path(storage) / f"{epoch:06d}"
    main = np.load(folder / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb = False
    return main, np.load(folder / data_name, allow_pickle=True)[0]


def segments(data, episodes):
    actions = data["a"]
    rows, policies = [], []
    for ep in range(actions.shape[0]):
        last, k = None, 0
        for t in range(actions.shape[1]):
            v = actions[ep, t]
            if not v.any() or (last is not None and np.allclose(v, last)):
                continue
            policies.append(v.copy())
            row = ep % len(episodes)
            rows.append((ep, episodes.context[row], episodes.stretch[row], round(episodes.rotation[row], 2), k,
                         int(data["v_r"][ep, t].argmax())))
            last, k = v, k + 1
    return np.array(policies), pd.DataFrame(rows, columns=["ep", "ctx", "stretch", "rot", "k", "node"])


def postures(data, episodes, epoch):
    active = data["a"].any(-1)
    touch = np.linalg.norm(data["ss"], axis=-1) > 1e-6
    rows = []
    for ep in range(active.shape[0]):
        idx = np.where(active[ep])[0]
        if len(idx) < 5:
            continue
        contact = idx[touch[ep, idx]]
        rows.append((f"{epoch}_{ep}", episodes.context[ep % len(episodes)], data["p"][ep, idx].mean(0),
                     data["p"][ep, contact].mean(0) if len(contact) else None))
    return rows


def participation(x):
    ev = np.linalg.eigvalsh(np.cov(x.T)).clip(0)
    return ev.sum() ** 2 / (ev**2).sum()


def permute_units(units, label, rng):
    # permute labels over whole (epoch, episode) units so repeated policies of one episode stay together
    first = pd.DataFrame({"unit": units, "label": label}).groupby("unit").label.first()
    mapping = dict(zip(first.index, rng.permutation(first.to_numpy(copy=True))))
    return pd.Series(units).map(mapping).values


def unit_null(policies, units, label, rng, n_perm):
    values = [eta2(policies, permute_units(units, label, rng)) for _ in range(n_perm)]
    return float(np.mean(values)), float(np.percentile(values, 95))


def node_effects(main, controller, steps=(30, 50)):
    from policy_map_glyphs import rollout

    protos = getattr(main, controller).stm_a.get_weights().T
    effects = []
    for proto in protos:
        snap = rollout(main, proto, 4, steps)
        effects.append(np.concatenate([q.ravel() for s in steps for q in snap[s]["polygons"].values()]))
    return np.array(effects)


def residual_node(policies, nodes):
    out = policies.copy()
    for n in np.unique(nodes):
        out[nodes == n] -= policies[nodes == n].mean(0)
    return out


def mi_time_weighted(data, main, policies, rng, n_shuffle):
    params = main.params
    actions = data["a"]
    mask = np.any(actions != 0, axis=2)
    mask[:, : params.drop_first_n_steps + params.policy_selection_steps] = False
    index = KMeans(10, n_init=5, random_state=0).fit(policies).predict(actions[mask])
    contexts = main.episode_dataset.context.values
    contexts = contexts[np.arange(actions.shape[0]) % len(contexts)]

    def mi(ctx, score=mutual_info_score):
        return score(np.repeat(ctx[:, None], actions.shape[1], 1)[mask], index)

    return (mi(contexts), float(np.mean([mi(rng.permutation(contexts)) for _ in range(n_shuffle)])),
            mi(contexts, adjusted_mutual_info_score))


def static_stats(args, rng):
    pooled, labels, protos, goal_protos, effect_rows = [], [], None, [], []
    mi_raw, mi_null, mi_adj = [], [], []
    posture_rows = []
    early_x, early_ctx, early_rot = [], [], []
    early_steps = [int(k) for k in args.posture_steps.split(",") if k]
    for epoch in parse_epochs(args.epochs):
        main, data = load(args.storage, epoch, args.data)
        policies, label = segments(data, main.episode_dataset)
        if len(policies) < 12:
            continue
        label["epoch"] = epoch
        posture_rows += postures(data, main.episode_dataset, epoch)
        pooled.append(policies)
        labels.append(label)
        protos = getattr(main, args.controller).stm_a.get_weights().T
        goal_protos.append(protos[label.node.values])
        effect_rows.append(node_effects(main, args.controller)[label.node.values])
        if early_steps:
            k0 = label[label.k == 0]
            early_x.append(node_postures(main, args.controller, early_steps)[k0.node.values])
            early_ctx.append(k0.ctx.values.astype(int))
            early_rot.append(k0.rot.values.astype(float))
        raw, null, adjusted = mi_time_weighted(data, main, policies, rng, args.n_perm_mi)
        mi_raw.append(raw)
        mi_null.append(null)
        mi_adj.append(adjusted)
    policies, label = np.vstack(pooled), pd.concat(labels, ignore_index=True)
    units = (label.epoch.astype(str) + "_" + label.ep.astype(str)).values
    first = (label.k == 0).values
    out = {"checkpoints": len(pooled), "segments": len(policies), "episodes": len(np.unique(units))}

    for c in (1, 2, 3):
        per_ep = label[label.ctx == c].groupby(["epoch", "ep"]).size()
        out[f"policies_per_episode_ctx{c}"] = float(per_ep.mean())

    dist = np.sqrt(((policies[:, None] - protos[None]) ** 2).sum(-1))
    out["policy_norm"] = float(np.linalg.norm(policies, axis=1).mean())
    out["prototype_norm"] = float(np.linalg.norm(protos, axis=1).mean())
    out["dist_to_prototype_over_norm"] = float(dist.min(1).mean() / out["prototype_norm"])
    out["nodes_used"] = int(len(np.unique(dist.argmin(1))))
    out["participation_policies"] = float(participation(policies))
    out["participation_prototypes"] = float(participation(protos))
    unit = protos / np.linalg.norm(protos, axis=1, keepdims=True)
    cos = unit @ unit.T
    side = int(np.sqrt(len(protos)))
    g = np.arange(side * side)
    grid_d = np.hypot((g // side)[:, None] - (g // side)[None], (g % side)[:, None] - (g % side)[None])
    iu = np.triu_indices(len(g), 1)
    out["cos_prototypes_neighbours"] = float(cos[iu][grid_d[iu] == 1].mean())
    out["cos_prototypes_far"] = float(cos[iu][grid_d[iu] > 6].mean())

    condition = (label.ctx.astype(str) + "_" + label.stretch.astype(str) + "_" + label.rot.astype(str)).values
    for name, lab in (("context", label.ctx.values), ("stretch", label.stretch.values),
                      ("rotation", label.rot.values), ("condition", condition)):
        for subset, sel in (("all", np.ones(len(label), bool)), ("first", first)):
            p, u, l = policies[sel], units[sel], lab[sel]
            observed = eta2(p, l)
            null_mean, null_p95 = unit_null(p, u, l, rng, args.n_perm)
            out[f"eta2_{name}_{subset}"] = float(observed)
            out[f"eta2_{name}_{subset}_null"] = null_mean
            out[f"eta2_{name}_{subset}_p95"] = null_p95

    fp, fc = policies[first], label.ctx.values[first]
    unit_fp = fp / np.linalg.norm(fp, axis=1, keepdims=True)
    cfp = unit_fp @ unit_fp.T
    iu = np.triu_indices(len(fp), 1)
    same = (fc[:, None] == fc[None])[iu]
    out["cos_first_same_context"] = float(cfp[iu][same].mean())
    out["cos_first_diff_context"] = float(cfp[iu][~same].mean())

    out["mi_context_policy"] = float(np.mean(mi_raw))
    out["mi_context_policy_shuffled"] = float(np.mean(mi_null))
    out["mi_context_policy_excess"] = out["mi_context_policy"] - out["mi_context_policy_shuffled"]
    out["ami_context_policy"] = float(np.mean(mi_adj))

    nodes, contexts = label.node.values, label.ctx.values
    goal_protos = np.vstack(goal_protos)
    out["mi_context_goal_node"] = float(mutual_info_score(contexts, nodes))
    out["mi_context_goal_node_shuffled"] = float(np.mean(
        [mutual_info_score(permute_units(units, contexts, rng), nodes) for _ in range(args.n_perm_mi)]))
    out["goal_nodes_used"] = int(len(np.unique(nodes)))
    out["eta2_goal_node"] = float(eta2(policies, nodes))
    out["eta2_goal_node_null"] = float(np.mean([eta2(policies, rng.permutation(nodes)) for _ in range(args.n_perm)]))
    residual = residual_node(policies, nodes)
    out["eta2_context_given_node"] = float(eta2(residual, contexts))
    out["eta2_context_given_node_null"], out["eta2_context_given_node_p95"] = unit_null(
        residual, units, contexts, rng, args.n_perm)
    total = ((policies - policies.mean(0)) ** 2).sum()
    out["noise_share"] = float(((policies - goal_protos) ** 2).sum() / total)
    out["eta2_context_goal_prototype"] = float(eta2(goal_protos, contexts))
    out["eta2_context_goal_prototype_null"], out["eta2_context_goal_prototype_p95"] = unit_null(
        goal_protos, units, contexts, rng, args.n_perm)
    effects = np.vstack(effect_rows)
    out["eta2_context_effect"] = float(eta2(effects, contexts))
    out["eta2_context_effect_null"], out["eta2_context_effect_p95"] = unit_null(effects, units, contexts, rng, args.n_perm)

    if early_steps:
        x_all, ctx_all, rot_all = np.vstack(early_x), np.concatenate(early_ctx), np.concatenate(early_rot)
        for j, k in enumerate(early_steps):
            out[f"early_spread_s{k}"] = float(x_all[:, j].std(0).mean())
            for name, (obs, null, p95) in early_eta2(x_all[:, j], ctx_all, rot_all, rng, args.n_perm).items():
                out[f"early_eta2_{name}_s{k}"], out[f"early_eta2_{name}_s{k}_null"], out[f"early_eta2_{name}_s{k}_p95"] = obs, null, p95
        out["early_rows"] = int(len(ctx_all))

    components = np.linalg.svd(protos - protos.mean(0), full_matrices=False)[2]
    for k in map(int, args.dims.split(",")):
        low = policies @ components[:k].T
        out[f"eta2_context_pc{k}"] = float(eta2(low, contexts))
        out[f"eta2_context_pc{k}_null"], out[f"eta2_context_pc{k}_p95"] = unit_null(low, units, contexts, rng, args.n_perm)

    for name, rows in (("posture", posture_rows), ("posture_contact", [r for r in posture_rows if r[3] is not None])):
        ids = np.array([r[0] for r in rows])
        ctx = np.array([r[1] for r in rows])
        x = np.array([r[2] if name == "posture" else r[3] for r in rows])
        out[f"eta2_{name}"] = float(eta2(x, ctx))
        out[f"eta2_{name}_null"], out[f"eta2_{name}_p95"] = unit_null(x, ids, ctx, rng, args.n_perm)
        out[f"{name}_episodes"] = len(rows)

    epochs_first = label.epoch.values[first]
    if len(np.unique(epochs_first)) >= 5:
        clf = LogisticRegression(max_iter=2000, C=0.1)
        cv = GroupKFold(n_splits=5)
        out["classifier_accuracy"] = float(cross_val_score(clf, fp, fc, groups=epochs_first, cv=cv).mean())
        out["classifier_accuracy_shuffled"] = float(np.mean([
            cross_val_score(clf, fp, rng.permutation(fc), groups=epochs_first, cv=cv).mean()
            for _ in range(args.n_perm_clf)]))
    return out


def episode_table(tr, episodes, obj_set="orig"):
    touch_cols = [f"s{i}" for i in range(40)]
    left_ids, right_ids = (range(s.start, s.stop) for s in inner_slices(obj_set))
    rows = []
    for ep, g in tr.groupby("episode_id"):
        touch = g[touch_cols].values.sum(1) > 0
        left = g[[f"s{i}" for i in left_ids]].values.sum(1) > 0
        right = g[[f"s{i}" for i in right_ids]].values.sum(1) > 0
        both = left & right
        run = longest = 0
        for flag in both:
            run = run + 1 if flag else 0
            longest = max(longest, run)
        goal_x, goal_y = g.prototype_x.values, g.prototype_y.values
        dist = np.hypot(g.touch_x.values - goal_x, g.touch_y.values - goal_y)
        rows.append({"ep": int(ep), "ctx": int(episodes.context[int(ep) % len(episodes)]),
                     "rot": round(float(np.degrees(episodes.rotation[int(ep) % len(episodes)])), 1),
                     "success": float(g.tr_id.nunique() >= 2), "match": g.match.mean(),
                     "max_match": g.match.max(), "touch": touch.mean(),
                     "hit2": (dist[touch] <= 2).mean() if touch.any() else 0.0,
                     "grasp": float(longest >= 5), "claw": float(np.abs(g.d4.values[both]).mean()) if both.any() else np.nan})
    return pd.DataFrame(rows)


def counterfactual(args, rng):
    main, _ = load(args.storage, parse_epochs(args.epochs)[-1], args.data)
    main.params.motor_noise = 0.0
    controller = getattr(main, args.controller)
    weights = controller.stm_a.get_weights().copy()
    protos = weights.T
    episodes = main.episode_dataset

    def evaluate(w, eseed):
        controller.stm_a.set_weights(w)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _, tr = main.evaluation_episodes(orig_controller=controller, epoch=0, n_episodes=args.n_episodes,
                                             render=None, save_stats=False, e_seed=eseed)
        controller.stm_a.set_weights(weights)
        return tr, float(re.search(r"eval success rate ([\d.]+)", buf.getvalue()).group(1))

    eseeds = [int(s) for s in args.eseeds.split(",")]
    tr0, _ = evaluate(weights, eseeds[0])
    group, count = node_groups(tr0, episodes, len(protos), args.min_segments)
    sizes = {c + 1: int((group == c).sum()) for c in range(3)}
    print(f"nodes by dominant context: {sizes}, unassigned {int((group < 0).sum())}")
    used = np.where(group >= 0)[0]

    def build(kind):
        p = protos.copy()
        if kind == "swap":
            for c in range(3):
                dst, src = used[group[used] == c], used[group[used] == (c + 1) % 3]
                if len(dst) and len(src):
                    p[dst] = protos[rng.choice(src, len(dst), replace=len(src) < len(dst))]
        elif kind == "shuffle_within_context":
            for c in range(3):
                idx = used[group[used] == c]
                p[idx] = protos[rng.permutation(idx)]
        elif kind == "shuffle_all_used":
            p[used] = protos[rng.permutation(used)]
        elif kind == "constant_mean":
            p[used] = protos[used].mean(0)
        return p.T

    rows, early = [], []
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    early_steps = [int(k) for k in args.posture_steps.split(",") if k]
    for kind in ("intact", "swap", "shuffle_within_context", "shuffle_all_used", "constant_mean"):
        for draw in range(1 if kind in ("intact", "constant_mean") else args.draws):
            w = build(kind) if kind != "intact" else weights
            for eseed in eseeds:
                tr, success = evaluate(w, eseed)
                table = episode_table(tr, episodes, getattr(main.params, "obj_set", "orig"))
                table["cond"], table["eseed"], table["draw"] = kind, eseed, draw
                rows.append(table)
                if early_steps:
                    er = early_rows(tr, episodes, onset, early_steps, int(np.sqrt(main.params.internal_size)))
                    er["cond"], er["eseed"], er["draw"] = kind, eseed, draw
                    early.append(er)
    table = pd.concat(rows, ignore_index=True)
    return table, sizes, (pd.concat(early, ignore_index=True) if early else None)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Statistics of the policies of a finished run")
    parser.add_argument("--storage", required=True, help="Run storage folder holding the epoch folders")
    parser.add_argument("--epochs", required=True, help="Comma list or start:stop:step, e.g. 500:1000:50,999")
    parser.add_argument("--data", default="data.npy", help="data.npy or data_par.npy")
    parser.add_argument("--controller", default="controller", help="controller or controller_par")
    parser.add_argument("--out", default=None, help="Prefix of the output files")
    parser.add_argument("--dims", default="3,10", help="Prototype principal components kept for the low-dimensional eta2")
    parser.add_argument("--posture-steps", default="10,20", help="Steps after the first policy onset for the early-posture eta2 (comma list, empty to skip)")
    parser.add_argument("--counterfactual", action="store_true")
    parser.add_argument("--eseeds", default="101,102,103")
    parser.add_argument("--n-episodes", type=int, default=36)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--min-segments", type=int, default=2)
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--n-perm-mi", type=int, default=50)
    parser.add_argument("--n-perm-clf", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    rng = np.random.default_rng(args.seed)
    stats = static_stats(args, rng)
    print(json.dumps(stats, indent=1))
    if args.out:
        Path(args.out + "_static.json").write_text(json.dumps(stats, indent=1))
    if args.counterfactual:
        table, sizes, early = counterfactual(args, rng)
        cols = ["success", "match", "max_match", "touch", "hit2", "grasp", "claw"]
        from size_effect import perturbed_cti

        main_run, _ = load(args.storage, parse_epochs(args.epochs)[-1], args.data)
        main_run.params.motor_noise = 0.0
        cti = perturbed_cti(main_run, getattr(main_run, args.controller), parse_epochs(args.epochs)[-1],
                            ("swap", "shuffle_within_context", "shuffle_all_used", "constant_mean"), args.draws, rng)
        print("Cell Transfer Index (headline; 1 = intact size x rotation structure, 0 = chance)")
        print(cti.groupby("cond", sort=False)[["cti", "size_ret", "rot_ret", "acc_cell"]].mean().round(3).to_string())
        if args.out:
            cti.to_csv(args.out + "_cti.csv", index=False)
        print("Legacy measures (success counts policy changes; not a size/rotation measure)")
        overall = table.groupby("cond")[cols].mean().round(3)
        by_ctx = table.groupby(["cond", "ctx"])[cols].mean().round(3)
        print(overall.to_string())
        print(by_ctx.to_string())
        if args.out:
            table.to_csv(args.out + "_counterfactual_episodes.csv", index=False)
            by_ctx.to_csv(args.out + "_counterfactual_by_context.csv")
            table.groupby(["cond", "ctx", "rot"])[cols].mean().round(3).to_csv(args.out + "_counterfactual_by_context_rotation.csv")
        if early is not None:
            summary, per_ep = paired_early(early)
            print(summary.round(3).to_string(index=False))
            if args.out:
                early.to_csv(args.out + "_early_postures.csv", index=False)
                summary.to_csv(args.out + "_early_paired_summary.csv", index=False)
                per_ep.to_csv(args.out + "_early_paired_episodes.csv", index=False)
