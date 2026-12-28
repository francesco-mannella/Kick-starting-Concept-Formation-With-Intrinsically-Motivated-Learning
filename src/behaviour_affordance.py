#!/usr/bin/env python
"""Behaviour-first affordance measure: cluster posture trajectories, score what they encode, replay actions across clusters."""
import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import size_effect as se

KS = range(3, 13)
TOUCH_BINS = 10
N_NULL = 20


def behaviour_features(joints):
    x = (joints - joints.mean((0, 1))) / np.maximum(joints.std((0, 1)), 1e-6)
    x = x.reshape(len(x), -1)
    return PCA(10, random_state=0).fit_transform(x)


def kmeans(x, k):
    return KMeans(k, n_init=10, random_state=0).fit(x)


def stability(x, k, n_split=20):
    rng, out = np.random.default_rng(0), []
    for _ in range(n_split):
        a, b = np.array_split(rng.permutation(len(x)), 2)
        out.append(adjusted_rand_score(kmeans(x[a], k).predict(x), kmeans(x[b], k).predict(x)))
    return float(np.mean(out))


def choose_k(x, ks=KS):
    sil = {k: silhouette_score(x, kmeans(x, k).labels_) for k in ks}
    return max(sil, key=sil.get), sil


def information(predictor, labels, n_null=N_NULL):
    """Cross-validated bits the predictor carries about the labels, above a permutation null, as a share of the label entropy."""
    _, y = np.unique(labels, return_inverse=True)
    k = y.max() + 1
    p = np.bincount(y) / len(y)
    h = -(p * np.log2(p)).sum()
    x = np.asarray(predictor, float)
    n = min(20, np.linalg.matrix_rank(x - x.mean(0)))
    x = PCA(n, random_state=0).fit_transform(x)

    def gain(y):
        ll = 0.0
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(x[tr], y[tr])
            prob = np.full((len(te), k), 1e-6)
            prob[:, model.classes_] = np.maximum(model.predict_proba(x[te]), 1e-6)
            ll -= np.log2(prob[np.arange(len(te)), y[te]] / prob.sum(1)).sum()
        return h - ll / len(y)

    rng = np.random.default_rng(0)
    null = np.mean([gain(rng.permutation(y)) for _ in range(n_null)])
    return float((gain(y) - null) / h)


def touch_profile(touch, onset):
    bins = np.array_split(np.arange(onset - 1, touch.shape[1]), TOUCH_BINS)
    return np.stack([(touch[:, b] > 0).mean(1) for b in bins], 1).reshape(len(touch), -1)


def load_main(root, seed, epoch):
    import __main__

    import box2dsim  # noqa: F401
    from SMMain import Main

    __main__.Main = Main
    name = f"parasite_{seed:03d}"
    main = np.load(f"{root}/{name}/simulations/{name}/storage/{epoch:06d}/main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb = False
    main.params.motor_noise, main.epoch = 0.0, epoch
    return main


def run(main, state, donor=None, actions=None, controller=None):
    """Evaluate the 360 episodes; with donor, episode i receives from policy onset the actions recorded in episode donor[i]."""
    from early_measures import evaluate_matched
    from SMEnv import SMEnv

    c, n, stime = controller or main.controller, len(main.episode_dataset), main.params.stime
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    index, logs, step = {}, [], SMEnv.step

    def hooked(env, action):
        i = index.setdefault(env, len(index))
        if i == len(logs):
            logs.append([])
        t = len(logs[i]) + 1
        if donor is not None and t >= onset:
            action = actions[donor[i], t - 1]
        obs = step(env, action)
        logs[i].append((np.array(action), np.array(obs["JOINT_POSITIONS"][:5]), np.array(obs["TOUCH_SENSORS"]),
                        np.array(obs["VISUAL_SENSORS"]).ravel() if t == onset - 1 else None,
                        np.array(obs["EYE_POS"]).ravel() if t == onset - 1 and "EYE_POS" in obs else None))
        return obs

    SMEnv.step = hooked
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tr = evaluate_matched(main, c, c.stm_a.get_weights().copy(), n, state)
    finally:
        SMEnv.step = step

    T = stime - 1
    pad = lambda log, j: np.stack([log[min(t, len(log) - 1)][j] for t in range(T)])
    out = dict(actions=np.stack([pad(log, 0) for log in logs]), joints=np.stack([pad(log, 1) for log in logs]),
               touch=np.stack([pad(log, 2) for log in logs]).astype(np.float32))
    out["visual"] = np.stack([log[onset - 2][3] for log in logs]).astype(np.float32)
    out["eye"] = np.stack([log[onset - 2][4] if log[onset - 2][4] is not None else np.zeros(2) for log in logs])
    cols = {"touch_xy": ["touch_x", "touch_y"], "proprio_xy": ["proprio_x", "proprio_y"], "visual_xy": ["visual_x", "visual_y"],
            "goal_xy": ["prototype_x", "prototype_y"], "match": ["match"], "goal_id": ["goal_id"]}
    for key, names in cols.items():
        out[key] = np.full((n, stime, len(names)), np.nan)
    out["d"] = np.zeros((n, se.WINDOW, 5))
    for ep, g in tr.groupby("episode_id"):
        for key, names in cols.items():
            out[key][ep, g.index.values] = g[names].values
        out["d"][ep] = g[["d1", "d2", "d3", "d4", "d5"]].values[: se.WINDOW]
    return out


def first_segment(intact, onset):
    gid = intact["goal_id"][..., 0]
    mask = np.zeros(gid.shape, bool)
    for i, g in enumerate(gid):
        for t in range(onset, len(g)):
            if g[t] != g[onset]:
                break
            mask[i, t] = True
    return mask


def goal_match(main, rec, intact, controller=None):
    """Match, and its touch part, of a run's touch and proprioception against the intact run's first goal at every step."""
    stime = main.params.stime
    contact = (rec["touch"] > 0).any(-1)
    contact = np.concatenate([contact, contact[:, -1:]], 1)[:, :stime]
    zeros = np.zeros_like(rec["touch_xy"])
    xy = [np.nan_to_num(rec[k], nan=1e3) for k in ("visual_xy", "touch_xy", "proprio_xy")]
    goal = np.nan_to_num(intact["goal_xy"][:, [main.params.drop_first_n_steps + main.params.policy_selection_steps]])
    match, per_mod = (controller or main.controller).computeMatchSimple(*xy, zeros, np.broadcast_to(goal, zeros.shape), ss_contact=contact)
    return match, per_mod[..., 1]


def segment_stats(match, mask):
    match = np.where(mask, match, np.nan)
    return np.nanmean(match, 1), np.nanmax(match, 1)


def first_event(match, touch_match, onset, touch_th, match_th, hold=None, inv=0.0):
    """First step where the touch match rises and the match exceeds its value at policy start; -1 and 0 when there is none."""
    rise = touch_match[:, onset + 1:] > touch_match[:, onset:-1] + touch_th
    gain = match[:, onset + 1:] - match[:, [onset]]
    if hold:
        # as SMMain runs it: its baseline is the match itself for the first action interval and 0 afterwards
        gain = np.where(np.arange(gain.shape[1]) < hold - 1, 0.0, match[:, onset + 1:])
    if inv > 0:
        with np.errstate(divide="ignore"):
            match_th = np.where(match[:, onset + 1:] > 0, np.maximum(match_th, inv / match[:, onset + 1:]), np.inf)
    hit = rise & (gain >= match_th)
    found = hit.any(1)
    t = np.where(found, hit.argmax(1) + onset + 1, -1)
    return t, np.where(found, gain[np.arange(len(t)), hit.argmax(1)], 0.0)


def match_inv(main, controller=None):
    # runs trained before match_incr_inv existed have no such parameter
    inv = getattr(main.params, "match_incr_inv", 0.0)
    if getattr(main.params, "match_incr_inv_comp", False):
        inv *= (controller or main.controller).getCompetenceGrid().mean()
    return inv


def switch_errors(intact, event_t, onset, a, T):
    """Episodes whose policy switch is not at the end of the action interval after the detected event."""
    gid = intact["goal_id"][:, onset:, 0]
    changed = np.isfinite(gid) & (gid != gid[:, :1])
    switch = np.where(changed.any(1), onset + changed.argmax(1), -1)
    expected = np.where((event_t >= 0) & ((event_t // a + 1) * a < T), (event_t // a + 1) * a, -1)
    return int((switch != expected).sum())


def draw_donors(labels, rng):
    """For each episode a random other episode of its own type, and one of a random other type."""
    n, types = len(labels), np.unique(labels)
    same, other = np.arange(n), np.arange(n)
    for i in range(n):
        mates = np.where((labels == labels[i]) & (np.arange(n) != i))[0]
        if len(mates):
            same[i] = rng.choice(mates)
        others = types[types != labels[i]]
        if len(others):
            other[i] = rng.choice(np.where(labels == rng.choice(others))[0])
    return same, other


def swap_gains(main, controller, k=8, seed=0):
    """Match gain at the event of the controller's own episodes, and of the same episodes run with the commands of a donor of the same type or of another type."""
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    a, T = main.params.action_steps, main.params.stime
    n, state = len(main.episode_dataset), controller.rng.get_state()
    intact = run(main, state, controller=controller)
    match, touch_match = goal_match(main, intact, intact, controller)
    event_t, event_inc = first_event(match, touch_match, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=match_inv(main, controller))
    labels = kmeans(behaviour_features(intact["joints"][:, onset - 1:]), k).labels_
    same, other = draw_donors(labels, np.random.default_rng(seed))
    valid = (event_t >= 0) & (np.bincount(labels)[labels] > 1)
    out = dict(gain_own=event_inc[valid].mean(), gain_events=(event_t >= 0).mean(), gain_types=len(np.unique(labels)),
               gain_rule_errors=switch_errors(intact, event_t, onset, a, T),
               movement_size=np.abs(np.diff(intact["joints"][:, onset:], axis=1)).sum((1, 2)).mean())
    share = np.bincount(labels) / n
    out["movement_types"] = np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())
    # the early-learning values of the same episodes, so the early pass can skip this checkpoint
    out.update(early_movement_size=out["movement_size"], early_movement_types=out["movement_types"], early_events=out["gain_events"],
               early_contact=(intact["touch"][:, onset:] > 0).any(-1).mean())
    for name, donors in (("same", same), ("other", other)):
        m, _ = goal_match(main, run(main, state, donors, intact["actions"], controller), intact, controller)
        out[f"gain_{name}"] = (m[np.arange(n), event_t] - m[:, onset])[valid].mean()
    out["gain_lost"] = (out["gain_same"] - out["gain_other"]) / out["gain_own"]
    out.update(null_success(main, controller, intact, state, seed=seed))
    return {key: float(v) for key, v in out.items()}


def null_success(main, controller, intact, state, draws=3, seed=0):
    """Success (at least two goal selections) of the controller's own episodes and with the prototypes of its used nodes shuffled among those nodes."""
    from early_measures import build_weights, evaluate_matched

    xy = intact["goal_xy"].reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(1)]
    protos = controller.stm_a.get_weights().T
    group = np.full(len(protos), -1)
    group[np.unique((np.round(xy[:, 0]) * int(np.sqrt(main.params.internal_size)) + np.round(xy[:, 1])).astype(int))] = 0
    rng, n = np.random.default_rng(seed), len(main.episode_dataset)
    null = []
    for _ in range(draws):
        tr = evaluate_matched(main, controller, build_weights("shuffle_all_used", protos, group, rng), n, state)
        null.append((tr.groupby("episode_id").goal_id.max() >= 1).mean())
    own = (np.nan_to_num(intact["goal_id"][..., 0], nan=-1).max(1) >= 1).mean()
    return dict(success_own=own, success_null=np.mean(null), success_above_null=own - np.mean(null))


def early_movement(main, controller, k=8, seed=0):
    """Movement size, effective number of movement types, fraction of steps in contact and fraction of episodes with an event of the controller's own episodes."""
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    intact = run(main, controller.rng.get_state(), controller=controller)
    match, touch_match = goal_match(main, intact, intact, controller)
    event_t, _ = first_event(match, touch_match, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=match_inv(main, controller))
    share = np.bincount(kmeans(behaviour_features(intact["joints"][:, onset - 1:]), k).labels_) / len(event_t)
    share = share[share > 0]
    return dict(early_movement_size=float(np.abs(np.diff(intact["joints"][:, onset:], axis=1)).sum((1, 2)).mean()),
                early_movement_types=float(np.exp(-(share * np.log(share)).sum())),
                early_contact=float((intact["touch"][:, onset:] > 0).any(-1).mean()),
                early_events=float((event_t >= 0).mean()))


def record(root, seed, epoch, out, rule="fixed"):
    path = Path(out) / f"aff_{seed}.npz"
    if path.exists():
        return path
    main = load_main(root, seed, epoch)
    assert main.params.modalities_weights[3] == 0, "match uses the action representation"
    assert main.params.credit_hold_steps == 0, "held events are not reproduced"
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    ds, state = main.episode_dataset, main.controller.rng.get_state()
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    n = len(ds)

    intact = run(main, state)
    mask = first_segment(intact, onset)
    match, touch_match = goal_match(main, intact, intact)
    thresholds = main.params.touch_incr_th, main.params.match_incr_th
    event_t, event_inc = first_event(match, touch_match, onset, *thresholds, inv=match_inv(main))
    a, T = main.params.action_steps, main.params.stime
    run_t = event_t if rule == "fixed" else first_event(match, touch_match, onset, *thresholds, hold=a)[0]
    event_error = switch_errors(intact, run_t, onset, a, T)
    rule_differs = float((run_t != event_t).mean())
    match_error = float(np.nanmax(np.abs(np.where(mask, match - intact["match"][..., 0], np.nan))))
    own = run(main, state, np.arange(n), intact["actions"])
    replay_error = float(max(np.abs(own[k] - intact[k]).max() for k in ("joints", "touch")))
    assert replay_error == 0 and match_error < 1e-6, f"replay error {replay_error}, match error {match_error}"
    assert event_error == 0, f"{event_error} episodes switch policy off the detected event"

    x = behaviour_features(intact["joints"][:, onset - 1:])
    k, sil = choose_k(x)
    labels = kmeans(x, k).labels_
    profile = touch_profile(intact["touch"], onset)
    rng = np.random.default_rng(seed)
    donors = np.zeros((k, n), int)
    dist, mean_match, max_match = np.zeros((k, n)), np.zeros((k, n)), np.zeros((k, n))
    replay_t, replay_inc, at_inc = np.zeros((k, n), int), np.zeros((k, n)), np.zeros((k, n))
    series = np.zeros((k, n, T), np.float32)
    for c in range(k):
        members = np.where(labels == c)[0]
        donors[c] = [rng.choice(members[members != i]) if (members != i).any() else i for i in range(n)]
        rec = run(main, state, donors[c], intact["actions"])
        dist[c] = np.linalg.norm(touch_profile(rec["touch"], onset) - profile, axis=1)
        m, touch_m = goal_match(main, rec, intact)
        series[c] = m
        mean_match[c], max_match[c] = segment_stats(m, mask)
        replay_t[c], replay_inc[c] = first_event(m, touch_m, onset, *thresholds)
        at_inc[c] = np.where(event_t >= 0, m[np.arange(n), event_t] - m[:, onset], np.nan)
    intact_mean, intact_max = segment_stats(match, mask)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, onset=onset, labels=labels, k=k, silhouette=[sil[i] for i in KS], donors=donors, touch_dist=dist,
                        mean_match=mean_match, max_match=max_match, intact_mean_match=intact_mean, intact_max_match=intact_max,
                        event_t=event_t, event_inc=event_inc, replay_event_t=replay_t, replay_event_inc=replay_inc,
                        rule_differs=rule_differs, at_event_inc=at_inc, replay_match=series, intact_match=match.astype(np.float32),
                        ctx=ds.context.values, rot=ds.rotation.values, rot0=ds.rot0.values, stretch=ds.stretch.values,
                        node=np.round(intact["goal_xy"][:, onset]).astype(int) @ [int(np.sqrt(main.params.internal_size)), 1],
                        **{key: intact[key] for key in ("joints", "touch", "visual", "eye", "visual_xy", "d")})
    return path


def composition(labels, cell, k):
    comp = np.array([[((labels == c) & (cell == j)).sum() for j in range(9)] for c in range(k)])
    row = {"cluster_cell_purity": float(comp.max(1).sum() / len(labels))}
    share = comp / comp.sum(1, keepdims=True)
    row["cells_per_cluster"] = float(np.mean(np.exp(-np.sum(share * np.log(np.where(share > 0, share, 1)), 1))))
    share = comp / comp.sum(0, keepdims=True)
    row["clusters_per_cell"] = float(np.mean(np.exp(-np.sum(share * np.log(np.where(share > 0, share, 1)), 0))))
    return row


def predictors(z):
    cell = se.cell_labels(z["ctx"], z["rot0"])
    onehot = np.eye(9)[cell]
    size = np.eye(3)[np.asarray(z["ctx"]) - 1]
    unit = lambda a: (a - a.mean(0)) / max(np.sqrt(a.var(0).sum()), 1e-9)
    deviation = np.c_[unit((z["rot"] - z["rot0"])[:, None]), unit(z["stretch"][:, None])]
    before = np.c_[unit(z["visual"]), unit(z["joints"][:, int(z["onset"]) - 2]), unit(z["eye"])]
    return {"before": before, "touch": touch_profile(z["touch"], int(z["onset"])), "cell": onehot,
            "cell_dev": np.c_[onehot, deviation], "size": size, "rotation": z["rot"][:, None], "stretch": z["stretch"][:, None],
            "visual_node": z["visual_xy"][:, int(z["onset"])]}


def analyse(path):
    z = dict(np.load(path))
    k, labels, n = int(z["k"]), z["labels"], len(z["labels"])
    x = behaviour_features(z["joints"][:, int(z["onset"]) - 1:])
    pred = predictors(z)
    row = {"k": k, "silhouette": float(max(z["silhouette"])), "stability": stability(x, k)}
    row.update({f"info_{name}": information(p, labels) for name, p in pred.items()})
    for name in ("before", "touch", "cell"):
        row[f"allk_{name}"] = [information(pred[name], kmeans(x, j).labels_, 5) for j in KS]
    row["allk_stability"] = [stability(x, j) for j in KS]

    within = np.arange(k)[:, None] == labels[None]
    valid = np.bincount(labels)[labels] > 1
    for key in ("touch_dist", "mean_match", "max_match"):
        row[f"{key}_within"] = float((z[key] * within).sum(0)[valid].mean())
        row[f"{key}_between"] = float(((z[key] * ~within).sum(0) / (k - 1))[valid].mean())
    row["touch_cost"] = row["touch_dist_between"] - row["touch_dist_within"]
    row["match_cost"] = row["mean_match_within"] - row["mean_match_between"]
    row["max_match_cost"] = row["max_match_within"] - row["max_match_between"]
    row["intact_mean_match"] = float(z["intact_mean_match"].mean())
    row["rule_differs"] = float(z["rule_differs"])
    row["intact_event_rate"] = float((z["event_t"] >= 0).mean())
    row["intact_event_inc"] = float(z["event_inc"][z["event_t"] >= 0].mean())
    had = z["event_t"] >= 0
    for key, v in (("event_inc", z["replay_event_inc"]), ("event_rate", (z["replay_event_t"] >= 0) * 1.0),
                   ("at_event_inc", np.nan_to_num(z["at_event_inc"]))):
        keep = (had if key == "at_event_inc" else np.ones(n, bool)) & valid
        row[f"{key}_within"] = float((v * within).sum(0)[keep].mean())
        row[f"{key}_between"] = float(((v * ~within).sum(0) / (k - 1))[keep].mean())
        row[f"{key}_lost"] = (row[f"{key}_within"] - row[f"{key}_between"]) / row[f"{key}_within"]

    profile = touch_profile(z["touch"], int(z["onset"]))
    unrelated = sum(np.linalg.norm(profile - p, axis=1).sum() for p in profile) / (n * (n - 1))
    for name in ("within", "between"):
        row[f"touch_kept_{name}"] = float(1 - row[f"touch_dist_{name}"] / unrelated)
    row["touch_cost_norm"] = row["touch_kept_within"] - row["touch_kept_between"]
    row["max_match_cost_norm"] = row["max_match_cost"] / row["max_match_within"]

    own = labels, np.arange(n)
    works = (z["touch_dist"] <= np.median(z["touch_dist"][own])) & (z["mean_match"] >= z["mean_match"][own][None] - 0.05)
    row["other_works"] = float((works & ~within).sum() / (~within).sum())
    row.update(composition(labels, se.cell_labels(z["ctx"], z["rot0"]), k))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("record", "analyse"))
    p.add_argument("--root", help="Sweep root with parasite_NNN run folders")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--epoch", type=int, default=1499)
    p.add_argument("--rule", choices=("fixed", "old"), default="fixed",
                   help="Event rule the run was trained with: fixed baseline, or the one before the match-baseline fix")
    p.add_argument("--parallel", type=int, default=5)
    args = p.parse_args()
    lo, hi = map(int, args.seeds.split("-"))
    seeds = range(lo, hi + 1)
    with ProcessPoolExecutor(args.parallel, max_tasks_per_child=1) as pool:
        if args.step == "record":
            jobs = [pool.submit(record, args.root, s, args.epoch, args.out, args.rule) for s in seeds]
            for job in jobs:
                print(job.result(), flush=True)
        else:
            import json

            rows = list(pool.map(analyse, [Path(args.out) / f"aff_{s}.npz" for s in seeds]))
            Path(args.out, "summary.json").write_text(json.dumps(dict(zip(map(str, seeds), rows)), indent=1))
            for key, value in rows[0].items():
                if not isinstance(value, list):
                    v = np.array([r[key] for r in rows])
                    print(f"{key:<22}{v.mean():9.3f} +- {v.std(ddof=1) / np.sqrt(len(v)):.3f}")


if __name__ == "__main__":
    main()
