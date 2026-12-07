#!/usr/bin/env python
"""Compute the Cell Transfer Index from saved checkpoints and add it to runs.db under the training keys."""
import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import episode_record as er
import localwandb
from size_effect import CTI_KINDS, cti_metrics, parse_seeds, perturbed_cti


def compute(root, name, epoch):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main

    __main__.Main = Main
    dump = er.storage(root, 0, name) / f"{epoch:06d}" / "main.dump.npy"
    main = np.load(dump, allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise = False, 0.0
    controllers = {"": main.controller}
    if name.startswith("parasite"):
        controllers["_par"] = main.controller_par
    metrics = {}
    for suffix, controller in controllers.items():
        with contextlib.redirect_stdout(io.StringIO()):
            cti = perturbed_cti(main, controller, epoch, CTI_KINDS, 1, np.random.default_rng(0), n_perm=0)
        metrics.update({f"eval_{k}{suffix}": float(v) for k, v in cti_metrics(cti).items()})
    return name, epoch, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--every", type=int, default=250, help="Checkpoint spacing; the last checkpoint is always included")
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    jobs = []
    for stage in ("parasite", "former"):
        for seed in parse_seeds(a.seeds):
            name = f"{stage}_{seed:03d}"
            found = sorted(int(d.parent.name) for d in er.storage(a.root, 0, name).glob("*/main.dump.npy"))
            jobs += [(a.root, name, e) for e in found if e % a.every == 0 or e == found[-1]]
    con = localwandb.connect(Path(a.root, "runs.db"))
    with ProcessPoolExecutor(a.parallel, max_tasks_per_child=1) as pool:
        for name, epoch, metrics in pool.map(compute, *zip(*jobs)):
            run_id = con.execute("SELECT max(id) FROM runs WHERE name = ?", (name,)).fetchone()[0]
            with con:
                con.executemany("INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?)",
                                [(run_id, epoch, k, v) for k, v in metrics.items() if np.isfinite(v)])
            print(name, epoch, len(metrics), flush=True)


if __name__ == "__main__":
    main()
