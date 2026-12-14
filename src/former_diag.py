#!/usr/bin/env python
"""Compare the yoked agent's final weights (Y, the former's start) with the agent's (A) and a fresh initialisation (F)."""
import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import behaviour_affordance as ba
import episode_record as er
import localwandb
import size_effect as se
from former_reset import KEYS, fresh_weights
from size_effect import parse_seeds

SWEEPS = {"gfb": "knorm2sigma3inv001gfb", "bil4": "knorm2sigma3inv001gfbbil4", "bil4c": "knorm2sigma3inv001gfbbil4c"}
MAPS = ["visual", "ssensory", "proprio"]


def spread(protos):
    d = np.linalg.norm(protos[:, None] - protos[None], axis=-1)
    return d[np.triu_indices(len(protos), 1)].mean()


def cosine(a, b):
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))


def best_match_cosine(a, b):
    """Mean over the prototypes of a of the cosine to their closest prototype of b, at any node."""
    unit = lambda w: (x := np.clip(w.T, 0, None)) / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return float((unit(a) @ unit(b).T).max(1).mean())


def weight_measures(main, weights, agent, state):
    c = main.controller
    c.load(weights={k: v.copy() for k, v in weights.items()})
    protos = weights["policy"].T
    centered = protos - protos.mean(0)
    ev = np.linalg.svd(centered, compute_uv=False) ** 2
    out = dict(policy_norm=np.linalg.norm(protos, axis=1).mean(), policy_spread=spread(protos),
               policy_dist_to_mean=np.linalg.norm(centered, axis=1).mean(), policy_rank=ev.sum() ** 2 / (ev ** 2).sum())

    p = main.params
    reps = c.getPoliciesFromPoints(c.radial_grid.astype(np.float32))[1]
    comp = c.get_global_local_competence(c.predict.spread(reps))
    incomp = comp["local_incompetence"]
    out.update(global_comp=comp["global_competence"],
               noise_sigma=(p.base_policy_noise + (p.max_policy_noise - p.base_policy_noise) * incomp).mean(),
               policy_lr=(p.base_lr + (p.max_lr - p.base_lr) * incomp).mean())

    for key in MAPS:
        out[f"{key}_spread"] = spread(weights[key].T)
        out[f"{key}_cos_agent"] = cosine(weights[key], agent[key])
        out[f"{key}_best_cos_agent"] = best_match_cosine(weights[key], agent[key])

    behaviour = ba.early_movement(main, c)
    c.rng.set_state(state)
    out.update(movement_size=behaviour["early_movement_size"], contact=behaviour["early_contact"], events=behaviour["early_events"])
    return out


def history(sweep, seed, mode):
    name = f"{mode}_{seed:03d}"
    con = localwandb.connect(Path(sweep, "runs.db"))
    run_id = con.execute("SELECT max(id) FROM runs WHERE name = ?", (name,)).fetchone()[0]
    series = lambda key: con.execute("SELECT step, value FROM metrics WHERE run_id = ? AND key = ? ORDER BY step",
                                     (run_id, key)).fetchall()
    out = {f"start_{k}": dict(series(f"eval_early_{k}")).get(0, np.nan) for k in ("movement_size", "contact", "events")}
    out["epochs_to_08"] = next((step for step, v in series("eval_episode_success_rate") if v >= 0.8), 1500)
    steps = pd.read_csv(Path(sweep, name, "internal_trajectory_data.csv"), nrows=100 * 18 * 200,
                        usecols=["epoch", "match_value_ss", "match_value_p", "sensory_change"])
    at_event = steps[steps.sensory_change]
    out["event_match_ep100"] = ((at_event.match_value_ss + at_event.match_value_p) / 2).mean()
    return out


def diagnose(root, tag, seed, epoch):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main

    __main__.Main = Main
    sweep = Path(root, SWEEPS[tag])
    last = er.storage(sweep, 0, f"parasite_{seed:03d}") / f"{epoch:06d}"
    main = np.load(last / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    load = lambda name: np.load(last / name, allow_pickle=True)[0]
    sets = {"Y": load("weights-parasite.npy"), "A": load("weights.npy"), "F": fresh_weights(sweep, seed, epoch)}
    state = main.controller.rng.get_state()
    rows = []
    for label, weights in sets.items():
        assert sorted(weights) == sorted(KEYS)
        main.controller.rng.set_state(state)
        with contextlib.redirect_stdout(io.StringIO()):
            row = dict(sweep=tag, seed=seed, set=label, **weight_measures(main, weights, sets["A"], state))
        if label != "F":
            row.update(history(sweep, seed, "former" if label == "Y" else "parasite"))
        rows.append(row)
    return rows


def summarize(table):
    lines = []
    measures = [c for c in table.columns if c not in ("sweep", "seed", "set")]
    for measure in measures:
        lines.append(f"\n## {measure}")
        for tag in SWEEPS:
            wide = table[table.sweep == tag].pivot(index="seed", columns="set", values=measure)
            text = f"{tag:6s}"
            for label in ("Y", "A", "F"):
                v = wide[label].dropna() if label in wide else []
                if len(v):
                    text += f"  {label} {v.mean():.4g} +- {v.sem():.2g}"
            if "F" in wide and wide.F.notna().all():
                diff = wide.Y - wide.F
                text += f"  | Y>F {(diff > 0).sum()}/{len(diff)}, Y<F {(diff < 0).sum()}/{len(diff)}"
                text += f", Wilcoxon p {wilcoxon(diff).pvalue:.3g}" if diff.any() else ""
            y = table[(table.sweep == tag) & (table.set == "Y")]
            if measure != "epochs_to_08" and y[measure].nunique() > 1:
                text += f"  | rho(Y, former epochs to .8) {spearmanr(y[measure], y.epochs_to_08).statistic:.2f}"
            lines.append(text)
        y = table[table.set == "Y"].pivot(index="seed", columns="sweep", values=measure)
        lines.append(f"Y bil4c>gfb {(y.bil4c > y.gfb).sum()}/{len(y)}, bil4c<gfb {(y.bil4c < y.gfb).sum()}/{len(y)}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="Folder holding the sweeps")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--epoch", type=int, default=1499)
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    jobs = [(a.root, tag, seed, a.epoch) for tag in SWEEPS for seed in parse_seeds(a.seeds)]
    with ProcessPoolExecutor(a.parallel, max_tasks_per_child=1) as pool:
        rows = [row for result in pool.map(diagnose, *zip(*jobs)) for row in result]
    table = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "diag.csv", index=False)
    (out / "summary.txt").write_text(summarize(table))


if __name__ == "__main__":
    main()
