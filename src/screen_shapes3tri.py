"""Reach and grasp search on the 9 shapes3tri conditions: cross-entropy search of a fixed posture, until --seconds per condition."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import box2dsim  # noqa: F401
import numpy as np

import screen_grasp3 as sg
from params import Parameters
from SMEnv import SMEnv
from touch_layout import inner_slices

sg.LEFT_INNER, sg.RIGHT_INNER = inner_slices("shapes3tri")
NAMES = {1: "triangle", 2: "disc", 3: "square"}


def cell(args):
    world, k, seconds, steps, pop = args
    p = Parameters()
    env = SMEnv(0, Parameters(obj_rotation_conditions=[p.obj_rotation_conditions[k]]))
    env.b2d_env.action_steps = steps + 1  # the view is not needed
    rng = np.random.default_rng(10 * world + k)
    end, n, touched, best = time.time() + seconds, 0, 0, (-1.0, None, None)
    while time.time() < end:
        mu, sd = np.full(5, 0.5), np.full(5, 0.3)
        for _ in range(6):
            samples = np.clip(rng.normal(mu, sd, (pop, 5)), 0, 1)
            results = [sg.run(env, world, sg.to_action(u), steps) for u in samples]
            scores = np.array([sg.score(r) for r in results])
            order = np.argsort(scores)[::-1]
            n += pop
            touched += sum(r["contact"] > 0 for r in results)
            if scores[order[0]] > best[0]:
                best = (scores[order[0]], samples[order[0]], results[order[0]])
            elite = samples[order[: pop // 8]]
            mu, sd = elite.mean(0), np.maximum(elite.std(0), 0.03)
            if time.time() > end:
                break
    return NAMES[world], k, n, touched, best[2], sg.to_action(best[1]).round(2).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=22)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--pop", type=int, default=32)
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(cell, [(w, k, a.seconds, a.steps, a.pop) for w in NAMES for k in range(3)]):
            print(*r)
