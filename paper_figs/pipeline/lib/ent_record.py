from config import SEEDS, upto
from config import STUDY, SWEEP, AN, OUT
import contextlib, io, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

BASE = AN / "ent/mind2"


def job(sweep, seed, epoch, per_cell):
    import __main__
    import box2dsim  # noqa: F401
    import behaviour_affordance as ba
    import size_effect as se
    from SMMain import Main

    __main__.Main = Main
    out = BASE / f"rec_{sweep}" / f"{seed}_{epoch:06d}_{per_cell}.npz"
    if out.exists():
        return out.name
    st = SWEEP / f"parasite_{seed}/simulations/parasite_{seed}/storage/{epoch:06d}"
    main = np.load(st / "main.dump.npy", allow_pickle=True)[0]
    gray = bool(getattr(main.params, "visual_gray", False))
    assert gray == (sweep == "gray") and main.params.visual_binary == (sweep == "bin"), (sweep, st)
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = per_cell, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    c = main.controller
    with contextlib.redirect_stdout(io.StringIO()):
        intact = ba.run(main, c.rng.get_state(), controller=c)
    match, touch_match = ba.goal_match(main, intact, intact, c)
    own_t = ba.first_event(match, touch_match, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=ba.match_inv(main, c))[0]
    node = np.round(intact["goal_xy"][:, onset]).astype(int) @ [int(round(main.params.internal_size ** 0.5)), 1]
    w = np.load(st / "weights.npy", allow_pickle=True)[0]
    ds = main.episode_dataset
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, own_t=own_t, node=node, joints=intact["joints"][:, onset - 1:onset + 100].astype(np.float32),
                        ctx=ds.context.values, rot0=ds.rot0.values, visual=w["visual"], policy=w["policy"])
    tmp.rename(out)
    return out.name


if __name__ == "__main__":
    sweep = sys.argv[1]
    assert sweep == 'gray'
    jobs = [(sweep, s, e, 40) for s in SEEDS for e in upto(250, 500, 1000)]
    jobs += [(sweep, s, e, 120) for s in SEEDS for e in (50, 100, 150, 200, 250)]
    with ProcessPoolExecutor(int(sys.argv[2]), max_tasks_per_child=1) as pool:
        for name in pool.map(job, *zip(*jobs)):
            print(name, flush=True)
    print("RECORD DONE", flush=True)
