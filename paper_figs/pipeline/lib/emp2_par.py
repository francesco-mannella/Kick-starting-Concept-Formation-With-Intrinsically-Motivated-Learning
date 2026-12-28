import sys, time
from pathlib import Path
import numpy as np
import __main__
import size_effect as se
from early_measures import evaluate_matched
from SMController import SMController
from SMMain import Main, inner_faces

FORCE = {"nodes": None, "pos": 0, "t0": None}
_choose = SMController.choose_policy


def choose(self, v_pt, v_rt, ss_rt, p_rt, goal_activation, t):
    if FORCE["nodes"] is None or t != FORCE["t0"]:
        return _choose(self, v_pt, v_rt, ss_rt, p_rt, goal_activation, t)
    nodes = FORCE["nodes"][FORCE["pos"]: FORCE["pos"] + len(v_rt)]
    FORCE["pos"] += len(v_rt)
    assert len(nodes) == len(v_rt)
    side = int(round(self.params.internal_size ** 0.5))
    pts = np.stack([nodes // side, nodes % side], 1).astype(np.float32)
    self.stm_a.get_point_and_representation = lambda out, sigma=None: (pts, self.stm_a.getRepresentation(pts, sigma))
    try:
        return _choose(self, v_pt, v_rt, ss_rt, p_rt, goal_activation, t)
    finally:
        del self.stm_a.get_point_and_representation


SMController.choose_policy = choose
__main__.Main = Main
D = ["d1", "d2", "d3", "d4", "d5"]
S = [f"s{i}" for i in range(40)]


class Agent:
    def __init__(self, root, seed, epoch, chunk, nchunks, stime):
        self.st = Path(root) / f"parasite_{seed}/simulations/parasite_{seed}/storage/{epoch:06d}"
        main = np.load(self.st / "main.dump.npy", allow_pickle=True)[0]
        assert main.params.visual_gray and not main.params.visual_binary, "not a gray run"
        main.params.use_wandb, main.params.motor_noise, main.epoch = False, 0.0, epoch
        main.params.stime = stime
        se.PER_CELL, se.SD_ROT_DEG, se.SD_STRETCH = 40, 5.0, 0.05
        full, main.obj_params_space = se.perturbed_dataset(main)
        full = full.reset_index(drop=True)
        self.idx = np.arange(len(full))[chunk::nchunks]
        self.ds = full.iloc[self.idx].reset_index(drop=True)
        main.episode_dataset = self.ds
        self.main, self.n = main, len(self.ds)
        self.side = int(round(main.params.internal_size ** 0.5))
        c = main.controller_par
        ref = np.load(self.st / 'weights-parasite.npy', allow_pickle=True)[0]
        assert np.allclose(c.stm_a.get_weights(), ref['policy']), 'not the parasite policy map'
        self.c, self.w, self.state = c, c.stm_a.get_weights().copy(), c.rng.get_state()
        self.left, self.right = inner_faces(main.params)
        self.onset = main.params.drop_first_n_steps + main.params.policy_selection_steps

    def run(self, nodes=None, raw=False):
        FORCE.update(nodes=None if nodes is None else np.asarray(nodes), pos=0, t0=self.onset)
        tr = evaluate_matched(self.main, self.c, self.w, self.n, self.state)
        assert nodes is None or FORCE["pos"] == self.n
        if raw:
            return tr
        return self.outcomes(tr)

    def outcomes(self, tr):
        ft = se.first_touch(tr, self.ds, self.main.params.obj_set)
        grasp, node0 = [], []
        for ep, g in tr.groupby("episode_id"):
            t = g[S].values
            both = (t[:, self.left].sum(1) > 0) & (t[:, self.right].sum(1) > 0)
            cur = best = 0
            for b in both:
                cur = cur + 1 if b else 0
                best = max(best, cur)
            grasp.append(best >= 5)
            node0.append(int(np.round(g.prototype_x.values[0]) * self.side + np.round(g.prototype_y.values[0])))
        touched, tip, grasp = np.nan_to_num(ft["touched"]), np.nan_to_num(ft["tip"]), np.array(grasp)
        e = np.where(grasp, 3, np.where(tip == 1, 2, np.where(touched == 1, 1, 0)))
        post = tr.groupby("episode_id")[D].last().values
        return e, post, np.array(node0)


if __name__ == "__main__":
    root, seed, epoch, chunk, nchunks, stime, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), Path(sys.argv[7])
    a = Agent(root, seed, epoch, chunk, nchunks, stime)
    t0 = time.time()
    e_free, p_free, node0 = a.run()
    e_chk, p_chk, _ = a.run(node0)
    print("free+check", round(time.time() - t0), "s; same effect", float((e_chk == e_free).mean()), "posture diff", float(np.abs(p_chk - p_free).max()), flush=True)
    E, P = [], []
    for nd in range(a.side ** 2):
        e, p, _ = a.run(np.full(a.n, nd))
        E.append(e); P.append(p)
        if nd % 10 == 9:
            print("forced", nd + 1, f"/ {a.side ** 2}", round(time.time() - t0), "s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"tmp_{seed}_{epoch:06d}_{chunk}.npz"
    np.savez_compressed(tmp, idx=a.idx, e_free=e_free, p_free=p_free, node0=node0, E=np.array(E, dtype=np.int8), P=np.array(P, dtype=np.float32), ctx=a.ds.context.values, rot0=a.ds.rot0.values, stime=stime)
    tmp.rename(out / f"emp2_{seed}_{epoch:06d}_{chunk}.npz")
    print("EMP2 DONE", flush=True)
