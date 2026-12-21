import contextlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

import os
ROOT = Path(os.environ.get("EARLY_ROOT", Path.home() / "tmp/kss/ln/early"))
OUT = ROOT / "goal"


def job(stage, seed, epoch):
    import __main__
    import box2dsim  # noqa: F401
    import behaviour_affordance as ba
    import episode_record as er
    import size_effect as se
    from SMMain import Main

    __main__.Main = Main
    name = f"{stage}_{seed:03d}"
    main = np.load(er.storage(str(ROOT), 0, name) / f"{epoch:06d}" / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 120, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    conditions = [("agent", main.controller)]
    for cond, c in conditions:
        path = OUT / f"{cond}_{seed}_{epoch:06d}.npz"
        if path.exists():
            continue
        n, state = len(main.episode_dataset), c.rng.get_state()
        event = lambda m, touch_m: ba.first_event(m, touch_m, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=ba.match_inv(main, c))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            intact = ba.run(main, state, controller=c)
        match, touch_match = ba.goal_match(main, intact, intact, c)
        own_t = event(match, touch_match)
        node = np.round(intact["goal_xy"][:, onset]).astype(int) @ [10, 1]
        np.savez_compressed(path, own_t=own_t, node=node)
    return name, epoch


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1])
    jobs = [("parasite", int(a.split(":")[0]), int(a.split(":")[1])) for a in sys.argv[2:]]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        for name, epoch in pool.map(job, *zip(*jobs)):
            print(name, epoch, flush=True)
    print("GOAL DONE", flush=True)
