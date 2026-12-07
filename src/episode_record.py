#!/usr/bin/env python
"""Evaluate trained active runs on perturbed episodes and store joints, touch and policy nodes per step."""
import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import size_effect as se

STEPS = np.arange(50, 151)
LEVELS = {"r5s5": (5.0, 0.05, 40), "r10s5": (10.0, 0.05, 40), "r15s5": (15.0, 0.05, 40), "r22s5": (22.5, 0.05, 40),
          "r5s10": (5.0, 0.10, 40), "r5s20": (5.0, 0.20, 40), "lab": (5.0, 0.05, 20)}


def storage(root, seed, run="parasite_{seed:03d}"):
    name = run.format(seed=seed)
    return Path(root).resolve() / name / "simulations" / name / "storage"


def load_main(root, seed, epoch):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main

    __main__.Main = Main
    main = np.load(storage(root, seed) / f"{epoch:06d}" / "main.dump.npy", allow_pickle=True)[0]
    main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
    return main


def record(root, seed, epoch, level, out):
    path = Path(out) / "records" / f"{level}_{seed}.npz"
    if path.exists():
        return path
    from early_measures import evaluate_matched
    from SMEnv import SMEnv

    main = load_main(root, seed, epoch)
    sd_rot, sd_stretch, se.PER_CELL = LEVELS[level]
    se.SD_ROT_DEG, se.SD_STRETCH = sd_rot, sd_stretch
    main.episode_dataset, main.obj_params_space = se.perturbed_dataset(main)
    ds, c = main.episode_dataset, main.controller
    logs, step = {}, SMEnv.step

    def logged(env, action):
        state = step(env, action)
        sim = env.b2d_env.sim
        logs.setdefault(env, []).append([sim.joints[j].angle for j in env.b2d_env.joint_names])
        return state

    SMEnv.step = logged
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tr = evaluate_matched(main, c, c.stm_a.get_weights().copy(), len(ds), c.rng.get_state())
    finally:
        SMEnv.step = step
    # the environments are stepped once per time step and were created in episode order
    joints = np.zeros((len(ds), len(STEPS), 7))
    for i, log in enumerate(logs.values()):
        log = np.array(log)
        joints[i] = log[np.minimum(STEPS - 1, len(log) - 1)]
    touch = np.zeros((len(ds), len(STEPS), 40))
    node = np.zeros((len(ds), len(STEPS), 2), int)
    d = np.zeros((len(ds), se.WINDOW, 5))
    for ep, g in tr.groupby("episode_id"):
        at = g.index.values[:, None] == STEPS[None]
        row, col = np.where(at)
        touch[ep, col] = g[[f"s{i}" for i in range(40)]].values[row]
        node[ep, col] = np.round(g[["prototype_x", "prototype_y"]].values[row]).astype(int)
        d[ep] = g[["d1", "d2", "d3", "d4", "d5"]].values[: se.WINDOW]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, joints=joints, touch=touch, node=node, d=d, ctx=ds.context.values, rot=ds.rotation.values,
                        rot0=ds.rot0.values, stretch=ds.stretch.values, obj_set=main.params.obj_set)
    return path


def record_all(root, seeds, epoch, levels, out, parallel):
    jobs = [(root, s, epoch, level, out) for s in seeds for level in levels]
    with ProcessPoolExecutor(parallel, max_tasks_per_child=1) as pool:
        for path in pool.map(record, *zip(*jobs)):
            print(path, flush=True)


def common_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--root", required=True, help="Sweep root with parasite_NNN run folders")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--epoch", type=int, default=1499)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--id", required=True, help="Short sweep id used in file names")
    p.add_argument("--name", required=True, help="Sweep name shown in the page")
    p.add_argument("--desc", default="")
    return p
