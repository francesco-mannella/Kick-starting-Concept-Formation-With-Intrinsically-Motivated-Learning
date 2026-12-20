import contextlib, io, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb"
OUT = ROOT / "analysis/grounding"


def job(stage, seed, epoch):
    import __main__
    import box2dsim  # noqa: F401
    import episode_record as er
    import size_effect as se
    from early_measures import evaluate_matched
    from SMMain import Main

    __main__.Main = Main
    name = f"{stage}_{seed:03d}"
    main = np.load(er.storage(str(ROOT), 0, name) / f"{epoch:06d}" / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    ds, n = main.episode_dataset, len(main.episode_dataset)
    conditions = [("agent", main.controller), ("parasite", main.controller_par)] if stage == "parasite" else [("former", main.controller)]
    for cond, c in conditions:
        path = OUT / f"{cond}_{seed}_{epoch:06d}.npz"
        if path.exists():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            tr = evaluate_matched(main, c, c.stm_a.get_weights().copy(), n, c.rng.get_state())
        cols = lambda names, dtype: tr[names].values.astype(dtype)
        np.savez_compressed(path, t=tr.index.values.astype(np.int16), episode=cols("episode_id", np.int16), goal_id=cols("goal_id", np.int16),
                            goal_xy=cols(["prototype_x", "prototype_y"], np.int8), touch_xy=cols(["touch_x", "touch_y"], np.int8),
                            touch=cols([f"s{i}" for i in range(40)], np.float32), joints=cols([f"d{i}" for i in range(1, 6)], np.float32),
                            match=cols("match", np.float32), proto=c.stm_ss.get_weights()[:40].T.astype(np.float32),
                            ctx=ds.context.values, rot0=ds.rot0.values)
    return name, epoch


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        jobs = [(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))]
    else:
        jobs = [(s, k, e) for s in ("parasite", "former") for k in range(100, 110) for e in (0, 250, 500, 750, 1000, 1250, 1499)]
    with ProcessPoolExecutor(8, max_tasks_per_child=1) as pool:
        for name, epoch in pool.map(job, *zip(*jobs)):
            print(name, epoch, flush=True)
    print("GROUNDING DONE", flush=True)
