import contextlib, io, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray"
OUT = Path.home() / "tmp/kss/ln/gray/events/why"


def job(seed):
    import __main__
    import box2dsim  # noqa: F401
    import behaviour_affordance as ba
    import episode_record as er
    import size_effect as se
    from SMMain import Main

    __main__.Main = Main
    name = f"former_{seed:03d}" if False else f"parasite_{seed:03d}"
    main = np.load(er.storage(str(ROOT), 0, name) / "001499" / "main.dump.npy", allow_pickle=True)[0]
    assert main.params.visual_gray
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, 1499
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    c = main.controller
    n, state = len(main.episode_dataset), c.rng.get_state()
    with contextlib.redirect_stdout(io.StringIO()):
        intact = ba.run(main, state, controller=c)
    inv = ba.match_inv(main, c)

    def event(rec):
        m, tm = ba.goal_match(main, rec, intact, c)
        return ba.first_event(m, tm, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=inv)[0]

    own = event(intact)
    window = ba.first_segment(intact, onset)
    end = window.shape[1] - 1 - window[:, ::-1].argmax(1)
    labels = ba.kmeans(ba.behaviour_features(intact["joints"][:, onset - 1:]), 8).labels_
    same, other = ba.draw_donors(labels, np.random.default_rng(0))
    A = intact["actions"]
    held = A.copy()
    held[:, onset - 1:] = A[:, [onset - 2]]
    ident = np.arange(n)
    res = dict(own=own, end=end, labels=labels, same=same, other=other, onset=onset, joints=intact["joints"],
               goal=intact["goal_xy"][:, onset], touch_first=np.where((intact["touch"] > 0).any(-1).any(-1), (intact["touch"] > 0).any(-1).argmax(1), -1))
    for key, donor, acts in (("identity", ident, A), ("same", same, A), ("other", other, A), ("still", ident, held)):
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ba.run(main, state, donor, acts, c)
        res[f"t_{key}"] = event(rec)
        res[f"j_{key}"] = rec["joints"]
    res["ds"] = np.array([str(x) for x in np.asarray(main.episode_dataset, dtype=object)[0]])
    np.savez_compressed(OUT / f"{seed}.npz", **res)
    return seed


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5, max_tasks_per_child=1) as pool:
        for s in pool.map(job, range(100, 110)):
            print(s, flush=True)
    print("DONE", flush=True)
