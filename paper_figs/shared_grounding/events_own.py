import contextlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb"
OUT = ROOT / "analysis/events_own"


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
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    conditions = [("agent", main.controller), ("parasite", main.controller_par)] if stage == "parasite" else [("former parasite", main.controller)]
    for cond, c in conditions:
        path = OUT / f"{cond.replace(' ', '_')}_{seed}_{epoch:06d}.npz"
        if path.exists():
            continue
        n, state = len(main.episode_dataset), c.rng.get_state()
        event = lambda m, touch_m: ba.first_event(m, touch_m, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=ba.match_inv(main, c))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            intact = ba.run(main, state, controller=c)
        match, touch_match = ba.goal_match(main, intact, intact, c)
        own_t = event(match, touch_match)
        np.savez(path, own_t=own_t, e_own=(own_t >= 0).mean())
    return name, epoch


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        jobs = [(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))]
    else:
        jobs = [(s, k, e) for s in ("parasite",) for k in range(100, 110) for e in (0, 250, 500, 1000, 1499)]
    with ProcessPoolExecutor(8, max_tasks_per_child=1) as pool:
        for name, epoch in pool.map(job, *zip(*jobs)):
            print(name, epoch, flush=True)
    print("OWN DONE", flush=True)
