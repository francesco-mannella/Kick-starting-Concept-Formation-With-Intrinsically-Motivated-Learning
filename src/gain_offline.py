#!/usr/bin/env python
"""Compute the match gain at the event with own movements and with donors of the same and of another type, and the number and size of the movements, from saved checkpoints; add it to runs.db under the training keys. With --early, only the movement and contact values of the first epochs (eval_early_* keys)."""
import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import behaviour_affordance as ba
import episode_record as er
import localwandb
import size_effect as se
from size_effect import parse_seeds


def compute(root, name, epoch, k, per_cell, measure="swap_gains"):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main

    __main__.Main = Main
    dump = er.storage(root, 0, name) / f"{epoch:06d}" / "main.dump.npy"
    main = np.load(dump, allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    assert main.params.modalities_weights[3] == 0, "match uses the action representation"
    assert main.params.credit_hold_steps == 0, "held events are not reproduced"
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = per_cell, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    controllers = {"": main.controller}
    if name.startswith("parasite"):
        controllers["_par"] = main.controller_par
    metrics = {}
    for suffix, controller in controllers.items():
        with contextlib.redirect_stdout(io.StringIO()):
            gains = getattr(ba, measure)(main, controller, k)
        metrics.update({f"eval_{key}{suffix}": v for key, v in gains.items()})
    return name, epoch, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--every", type=int, default=250, help="Checkpoint spacing; the last checkpoint is always included")
    p.add_argument("--epochs", type=int, nargs="+", default=None, help="Checkpoints to use instead of --every")
    p.add_argument("--types", type=int, default=8, help="Number of movement types")
    p.add_argument("--per-cell", type=int, default=40, help="Perturbed episodes per size x rotation cell")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--early", type=int, default=0, help="Instead, the early movement values every --every epochs up to this epoch")
    p.add_argument("--stages", nargs="+", default=["parasite", "former"])
    p.add_argument("--skip-done", action="store_true", help="Skip checkpoints whose values are already in runs.db")
    a = p.parse_args()
    con = localwandb.connect(Path(a.root, "runs.db"))
    jobs = []
    for stage in a.stages:
        for seed in parse_seeds(a.seeds):
            name = f"{stage}_{seed:03d}"
            found = sorted(int(d.parent.name) for d in er.storage(a.root, 0, name).glob("*/main.dump.npy"))
            if a.early:
                jobs += [(a.root, name, e, a.types, a.per_cell, "early_movement") for e in found if e % a.every == 0 and e <= a.early]
            else:
                jobs += [(a.root, name, e, a.types, a.per_cell) for e in found if (e in a.epochs if a.epochs else e % a.every == 0 or e == found[-1])]
    if a.skip_done:
        key = "eval_early_contact" if a.early else "eval_gain_own"
        done = set(con.execute("SELECT r.name, m.step FROM metrics m JOIN runs r ON r.id = m.run_id WHERE m.key = ?", (key,)))
        jobs = [j for j in jobs if (j[1], j[2]) not in done]
    if not jobs:
        return
    with ProcessPoolExecutor(a.parallel, max_tasks_per_child=1) as pool:
        for name, epoch, metrics in pool.map(compute, *zip(*jobs)):
            run_id = con.execute("SELECT max(id) FROM runs WHERE name = ?", (name,)).fetchone()[0]
            with con:
                con.executemany("INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?)",
                                [(run_id, epoch, k, v) for k, v in metrics.items() if np.isfinite(v)])
            print(name, epoch, len(metrics), flush=True)


if __name__ == "__main__":
    main()
