import contextlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

import os
ROOT = Path(os.environ.get("EARLY_ROOT", Path.home() / "tmp/kss/ln/early"))
OUT = ROOT / "eval"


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
        path = OUT / f"{cond}_{seed}_{epoch:06d}.json"
        if path.exists():
            continue
        n, state = len(main.episode_dataset), c.rng.get_state()
        event = lambda m, touch_m: ba.first_event(m, touch_m, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=ba.match_inv(main, c))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            intact = ba.run(main, state, controller=c)
        match, touch_match = ba.goal_match(main, intact, intact, c)
        own_t = event(match, touch_match)
        ds = main.episode_dataset
        np.savez_compressed(OUT / f"{cond}_{seed}_{epoch:06d}.npz", own_t=own_t, joints=intact["joints"][:, onset - 1:onset + 100].astype(np.float32), ctx=ds.context.values, rot0=ds.rot0.values)
        window = ba.first_segment(intact, onset)
        end = window.shape[1] - 1 - window[:, ::-1].argmax(1)
        labels = ba.kmeans(ba.behaviour_features(intact["joints"][:, onset - 1:]), 8).labels_
        same, other = ba.draw_donors(labels, np.random.default_rng(0))
        valid = (own_t >= 0) & (np.bincount(labels)[labels] > 1)
        own = own_t >= 0
        out = dict(condition=cond, seed=seed, epoch=epoch, e_own=own.mean(), own_outside_window=int((own & (own_t > end)).sum()))
        gain = {"own": (match[np.arange(n), own_t] - match[:, onset])[valid].mean() if valid.any() else np.nan}
        donors = {"same": same, "other": other}
        for key, donor in donors.items():
            with contextlib.redirect_stdout(io.StringIO()):
                rec = ba.run(main, state, donor, intact["actions"], c)
            m, touch_m = ba.goal_match(main, rec, intact, c)
            t = event(m, touch_m)
            hit, anywhere = (t >= 0) & (t <= end), t >= 0
            out.update({f"e_{key}": hit.mean(), f"e_{key}_episode": anywhere.mean(),
                        f"e_{key}_restricted": hit[valid].mean() if valid.any() else np.nan})
            gain[key] = (m[np.arange(n), own_t] - m[:, onset])[valid].mean() if valid.any() else np.nan
        e = out["e_own"]
        out["lost"] = (out["e_same"] - out["e_other"]) / e if e > 0 else np.nan
        out["lost_episode_window"] = (out["e_same_episode"] - out["e_other_episode"]) / e if e > 0 else np.nan
        out["lost_restricted"] = out["e_same_restricted"] - out["e_other_restricted"]
        out["old_gain_lost"] = (gain["same"] - gain["other"]) / gain["own"]
        path.write_text(json.dumps({k: (v if isinstance(v, (str, int)) else float(v)) for k, v in out.items()}))
    return name, epoch


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1])
    jobs = [("parasite", int(a.split(":")[0]), int(a.split(":")[1])) for a in sys.argv[2:]]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        for name, epoch in pool.map(job, *zip(*jobs)):
            print(name, epoch, flush=True)
    print("EARLY DONE", flush=True)
