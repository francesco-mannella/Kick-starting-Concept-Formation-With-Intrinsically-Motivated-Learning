import contextlib, io, os, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
import behaviour_affordance as ba
import emp2 as m
import emp2_par as mp
import size_effect as se

group, seed, epoch, chunk, nchunks, check = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), len(sys.argv) > 6
mod = dict(agent=m, parasite=mp, former=m)[group]
m.SMController.choose_policy = mod.choose
a = mod.Agent(os.environ["CKPT"] + ("/former" if group == "former" else "/parasite"), seed, epoch, 0, 1, 200)
main, c, on, par = a.main, a.c, a.onset, a.main.params
W, SIDE = 100, a.side
N = SIDE ** 2
G = np.stack([np.arange(N) // SIDE, np.arange(N) % SIDE], 1).astype(float)
inv, pos = ba.match_inv(main, c), se.sensor_tables(par.obj_set)[0]
stop = par.cum_match_stop_th


def run(ds, nodes=None, hold=False):
    main.episode_dataset, par.cum_match_stop_th = ds, 1e9 if hold else stop
    mod.FORCE.update(nodes=None if nodes is None else np.asarray(nodes), pos=0, t0=on)
    with contextlib.redirect_stdout(io.StringIO()):
        r = ba.run(main, a.state, controller=c)
    par.cum_match_stop_th = stop
    n = np.round(r["goal_xy"][:, on]).astype(int) @ [SIDE, 1]
    assert nodes is None or (n == nodes).all()
    return n, r


def score(r):
    """Event step of every episode for each goal of the map, and rank of each goal's touch and posture match at that step."""
    con = (r["touch"] > 0).any(-1)
    con = np.concatenate([con, con[:, -1:]], 1)[:, :par.stime, None]
    xy = [np.nan_to_num(r[k], nan=1e3)[:, :, None] for k in ("visual_xy", "touch_xy", "proprio_xy")]
    M, per = c.computeMatchSimple(*xy, np.zeros_like(xy[0]), G, ss_contact=con)
    T = np.stack([ba.first_event(M[..., g], per[..., g, 1], on, par.touch_incr_th, par.match_incr_th, inv=inv)[0] for g in range(N)], 1)
    fit = per[..., 1] + per[..., 2]
    at = fit[np.arange(len(T))[:, None], T]
    rank = (at > np.take_along_axis(at, np.arange(N)[None, :, None], 2)).sum(2)
    return T.astype(np.int16), np.where(T >= 0, rank, N).astype(np.int16)


def effect(touch):
    t = touch[:, on - 1:] > 0
    both = t[..., a.left].any(-1) & t[..., a.right].any(-1)
    k = np.cumsum(both, 1); k = np.pad(k, ((0, 0), (1, 0))); grasp = (k[:, 5:] - k[:, :-5] == 5).any(1)
    any_ = t.any(-1); first = any_.argmax(1); tip = np.array([(pos[t[i, f]] >= 1.7).any() if any_[i].any() else False for i, f in enumerate(first)])
    return np.where(grasp, 3, np.where(tip, 2, np.where(any_.any(1), 1, 0))).astype(np.int8)


def held(ds, nodes):
    """Movement, effect, event step and rank of the episodes ds (one batch) with each goal held: the steps before the goal choice run once, then one forked process per goal."""
    res, child = [], []

    def choose(self, *x):
        if x[-1] != on or child:
            return mod.choose(self, *x)
        for nd in nodes:
            rd, wr = os.pipe()
            pid = os.fork()
            if pid == 0:
                child.extend((nd, wr))
                mod.FORCE.update(nodes=np.full(len(ds), nd), pos=0, t0=on)
                return mod.choose(self, *x)
            os.close(wr)
            with os.fdopen(rd, "rb") as f:
                data = f.read()
            assert os.waitpid(pid, 0)[1] == 0, f"goal {nd} failed"
            res.append(pickle.loads(data))
        raise StopIteration

    main.episode_dataset, par.cum_match_stop_th = ds, 1e9
    m.SMController.choose_policy = choose
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = ba.run(main, a.state, controller=c)
        nd, wr = child
        assert (np.round(r["goal_xy"][:, on]).astype(int) @ [SIDE, 1] == nd).all()
        with os.fdopen(wr, "wb") as f:
            pickle.dump((r["joints"][:, on - 1:on + W].astype(np.float32), effect(r["touch"]), *score(r)), f)
        os._exit(0)
    except StopIteration:
        return res
    except BaseException:
        if child:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        raise
    finally:
        m.SMController.choose_policy, par.cum_match_stop_th = mod.choose, stop


full = a.ds
obj = np.unique([f"{x}_{y:.3f}" for x, y in zip(full.context, np.round(full.rot0 / (np.pi / 8)))], return_inverse=True)[1]
idx = np.concatenate([np.where(obj == o)[0][:10] for o in range(9)])
assert len(idx) == 90
sub = full.iloc[idx].reset_index(drop=True)
t0 = time.time()
out = Path(os.environ["S"]) / "out" / f"{group}_{seed}_{epoch:06d}_{chunk}.npz"

if check:
    n, fr = run(sub); _, ho = run(sub, n, True); print("two runs", round(time.time() - t0), "s", flush=True)
    own = ba.first_event(*ba.goal_match(main, fr, fr, c), on, par.touch_incr_th, par.match_incr_th, inv=inv)[0]
    T, R = score(ho); mine = T[np.arange(90), n]
    A = par.action_steps
    same = [np.abs(fr["joints"][i, :(own[i] // A + 1) * A if own[i] >= 0 else None] - ho["joints"][i, :(own[i] // A + 1) * A if own[i] >= 0 else None]).max() for i in range(90)]
    print("group", group, "stime", par.stime, "onset", on, "action steps", A, "cum_match_stop_th", stop, "weights", par.modalities_weights)
    print("switch errors in the free run", ba.switch_errors(fr, own, on, A, par.stime))
    print("goal held in the held run", bool((ho["goal_id"][:, on:-1, 0] == ho["goal_id"][:, [on], 0]).all()))
    print("event step equal, held against free", (mine == own).mean(), "events", (own >= 0).mean())
    print("largest joint difference up to the event", max(same), "after it", np.abs(fr["joints"] - ho["joints"]).max())
    print("effects held", np.bincount(effect(ho["touch"]), minlength=4), "free", np.bincount(effect(fr["touch"]), minlength=4))
    t1 = time.time(); score(ho); print("scoring", round(time.time() - t1, 1), "s")
    r = R[np.arange(90), n]; print("rank of own goal at the event: median", np.median(r[mine >= 0]), "in top tenth:", (r[mine >= 0] < N // 10).mean())
    sys.exit()

free = run(full)[0] if chunk == 0 else np.zeros(0, int)
nodes = np.arange(N)[chunk::nchunks]
batches = [held(sub.iloc[i:i + par.batch_size].reset_index(drop=True), nodes) for i in range(0, len(sub), par.batch_size)]
J, E, T, R = (np.concatenate([[g[k] for g in b] for b in batches], 1) for k in range(4))
tmp = out.with_name("tmp_" + out.name)
np.savez_compressed(tmp, nodes=nodes, J=J, E=E, T=T, R=R, free=free, obj_full=obj, idx=idx)
tmp.rename(out)
print("GOALS DONE", len(nodes), "nodes", round(time.time() - t0), "s", flush=True)
