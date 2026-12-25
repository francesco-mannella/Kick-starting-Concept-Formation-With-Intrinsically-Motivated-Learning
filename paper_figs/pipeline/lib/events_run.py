from config import SEEDS
from config import STUDY, SWEEP, AN, OUT
import contextlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = SWEEP
OUT = SWEEP / "analysis/events_lost"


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
    assert main.params.visual_gray and not main.params.visual_binary, "not a gray run"
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    onset = main.params.drop_first_n_steps + main.params.policy_selection_steps
    conditions = [("agent", main.controller), ("parasite", main.controller_par)] if stage == "parasite" else [("former parasite", main.controller)]
    for cond, c in conditions:
        path = OUT / f"{cond.replace(' ', '_')}_{seed}_{epoch:06d}.json"
        if path.exists():
            continue
        n, state = len(main.episode_dataset), c.rng.get_state()
        event = lambda m, touch_m: ba.first_event(m, touch_m, onset, main.params.touch_incr_th, main.params.match_incr_th, inv=ba.match_inv(main, c))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            intact = ba.run(main, state, controller=c)
        match, touch_match = ba.goal_match(main, intact, intact, c)
        own_t = event(match, touch_match)
        window = ba.first_segment(intact, onset)
        end = window.shape[1] - 1 - window[:, ::-1].argmax(1)
        labels = ba.kmeans(ba.behaviour_features(intact["joints"][:, onset - 1:]), 8).labels_
        same, other = ba.draw_donors(labels, np.random.default_rng(0))
        valid = (own_t >= 0) & (np.bincount(labels)[labels] > 1)
        own = own_t >= 0
        out = dict(condition=cond, seed=seed, epoch=epoch, e_own=own.mean(), own_outside_window=int((own & (own_t > end)).sum()))
        gain = {"own": (match[np.arange(n), own_t] - match[:, onset])[valid].mean() if valid.any() else np.nan}
        donors = {"same": same, "other": other}
        if len(sys.argv) > 1:
            donors["identity"] = np.arange(n)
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
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: (v if isinstance(v, (str, int)) else float(v)) for k, v in out.items()}))
        tmp.rename(path)
        if len(sys.argv) > 1:
            print(out)
    return name, epoch


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        jobs = [(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))]
    else:
        jobs = [(s, k, e) for s in __import__("os").environ.get("EVENT_STAGES", "parasite former").split() for k in SEEDS for e in map(int, __import__("os").environ["EVENT_EPOCHS"].split())]
    with ProcessPoolExecutor(int(__import__('os').environ.get('NPROC', 9)), max_tasks_per_child=1) as pool:
        for name, epoch in pool.map(job, *zip(*jobs)):
            print(name, epoch, flush=True)
    print("EVENTS DONE", flush=True)
