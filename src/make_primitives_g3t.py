import glob
import json
import sys

import box2dsim  # noqa: F401
import numpy as np

from params import Parameters
from SMAgent import SMAgent
from SMEnv import SMEnv
from touch_layout import inner_slices

POS = [16.14, 6.2]
ROTS = [0.0, 0.392699, 0.785398]
LEFT, RIGHT = inner_slices("grasp3t")
AMP = Parameters().policy_params_amplitude


def make_params(rot=None):
    rots = ROTS if rot is None else [rot]
    return Parameters(obj_set="grasp3t", obj_pos_kind={k: POS for k in ("still", "movable", "controllable")},
                      obj_stretch_conditions=[1], obj_rotation_conditions=rots, policy_base_arm=[0.8, -1.3, -1.3], policy_base=1.3,
                      visual_pixels=24, visual_binary=True, visual_gray=False, visual_size=576, fovea_range=8.0, motor_noise=0.0)


def collect_states(n_episodes=60, steps=100, seed=0):
    p = make_params()
    env = SMEnv(seed, p)
    agent = SMAgent(env)
    rng = np.random.RandomState(seed)
    H = []
    for e in range(n_episodes):
        state = env.reset(e % 3 + 1)
        agent.updatePolicy(rng.randn(p.policy_size) * 2.0)
        for _ in range(steps):
            pos = state["EYE_POS"][::-1]
            gs = np.hstack([state["TOUCH_SENSORS"], state["JOINT_POSITIONS"][:5], pos])
            H.append(agent.grip_agent.grip.hidden(gs))
            state = env.step(agent.step(state))
    return np.array(H)


def fit(H, outputs, lam=1e-2):
    T = np.arctanh(np.clip(np.asarray(outputs), -0.97, 0.97))
    A = H.T @ H + lam * np.eye(H.shape[1])
    P = np.stack([np.linalg.solve(A, H.T @ np.tile(t, (len(H), 1))) for t in T]) / AMP
    return P


def pad_to_norm(P, H, target, rel=0.01, seed=0):
    """Add to every primitive a random component in the directions where the hidden features (rows of H) have almost no variance, so the weight norm reaches target while the state-wise output stays the same."""
    _, sv, Vt = np.linalg.svd(H, full_matrices=True)
    null = Vt[: len(sv)][sv < rel * sv[0]] if len(sv) == H.shape[1] else Vt[sv < rel * sv[0]]
    rng = np.random.RandomState(seed)
    out = []
    for p in P.reshape(len(P), H.shape[1], -1):
        z = rng.randn(len(null), p.shape[1])
        n = null.T @ z
        n *= np.sqrt(max(target ** 2 - np.sum(p ** 2), 0.0)) / np.linalg.norm(n)
        out.append(p + n)
    return np.stack(out).reshape(len(P), -1)


def replay(P, world, rot, steps=160):
    p = make_params(rot)
    env = SMEnv(0, p)
    agent = SMAgent(env)
    agent.updatePolicy(P.reshape(-1))
    state = env.reset(world)
    run = best = both = 0
    claw = []
    for _ in range(steps):
        state = env.step(agent.step(state))
        t = np.asarray(state["TOUCH_SENSORS"])
        l, r = t[LEFT].sum() > 0, t[RIGHT].sum() > 0
        run = run + 1 if (l and r) else 0
        both += l and r
        best = max(best, run)
        claw.append(np.abs(state["JOINT_POSITIONS"][3:7]).sum())
    return best, int(both), float(np.mean(claw))


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    best = {}
    for f in sorted(glob.glob(f"{src}/cem_w*_s*.json")):
        d = json.load(open(f))
        if d["world"] not in best or d["score"] > best[d["world"]]["score"]:
            best[d["world"]] = d
    outputs = [best[w]["o"] for w in (1, 2, 3)]
    for w in (1, 2, 3):
        print("world", w, "seed", best[w]["seed"], "score", round(best[w]["score"], 1), "runs", [p["run"] for p in best[w]["profile"]], "o", np.round(best[w]["o"], 2))
    H = collect_states()
    P = fit(H, outputs)
    print("hidden samples", H.shape, "primitive norms", [round(float(np.linalg.norm(p)), 1) for p in P])
    pred = np.tanh(AMP * np.einsum("nh,kho->kno", H, P.reshape(3, 75, 5)))
    for k in range(3):
        print("primitive", "SML"[k], "target", np.round(outputs[k], 2), "mean", pred[k].mean(0).round(2), "std over states", pred[k].std(0).round(3))
    hn = float(np.linalg.norm(H, axis=1).mean())
    print("mean hidden norm", round(hn, 2), "sigma_p for a 0.25 jitter of the tanh output:", round(0.25 / (AMP * hn), 2))
    np.save(out, P.reshape(3, -1))
    print("replay: rows = primitive S,M,L; columns = object size S,M,L; each cell = longest two-sided run at rotations 0, 22.5, 45")
    for k in range(3):
        cells = []
        for w in (1, 2, 3):
            cells.append([replay(P[k], w, r)[0] for r in ROTS])
        print("SML"[k], cells)
