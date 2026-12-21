import contextlib, io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray"
OUT = Path.home() / "tmp/kss/ln/gray/events/dist"
DONORS = 3


def job(cond, seed):
    import __main__
    import box2dsim  # noqa: F401
    import behaviour_affordance as ba
    import episode_record as er
    import size_effect as se
    from SMMain import Main

    __main__.Main = Main
    name = f"{'former' if cond == 'former' else 'parasite'}_{seed:03d}"
    main = np.load(er.storage(str(ROOT), 0, name) / "001499" / "main.dump.npy", allow_pickle=True)[0]
    assert main.params.visual_gray
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, 1499
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    c = main.controller_par if cond == "parasite" else main.controller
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
    valid = np.where(own >= 0)[0]
    rng = np.random.default_rng(seed)
    dist, hit, episode = [], [], []
    for k in range(DONORS + 1):
        donor = np.arange(n) if k == 0 else (np.arange(n) + rng.integers(1, n, n)) % n
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ba.run(main, state, donor, intact["actions"], c)
        t = event(rec)
        for i in valid:
            d = rec["joints"][i, onset - 1:own[i]] - intact["joints"][i, onset - 1:own[i]]
            dist.append(np.sqrt((d ** 2).sum(-1).mean()))
            hit.append(0 <= t[i] <= end[i])
            episode.append(i)
    np.savez_compressed(OUT / f"{cond}_{seed}.npz", dist=dist, hit=hit, episode=episode,
                        identity=np.repeat([True] + [False] * DONORS, len(valid)), events=len(valid), n=n)
    return cond, seed, len(valid)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for c in ("agent", "parasite", "former") for s in range(100, 110)]
    with ProcessPoolExecutor(8, max_tasks_per_child=1) as pool:
        for r in pool.map(job, *zip(*jobs)):
            print(*r, flush=True)
    print("DONE", flush=True)
