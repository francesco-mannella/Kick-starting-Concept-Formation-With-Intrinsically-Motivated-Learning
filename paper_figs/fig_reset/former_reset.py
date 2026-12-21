#!/usr/bin/env python
"""Build one pilot root per arm: the yoked agent's final weights with the arm's keys replaced by those of a fresh initialisation."""
import argparse
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np

import episode_record as er
from size_effect import parse_seeds

ARMS = {
    "ctrl": [],
    "pol": ["policy"],
    "comp": ["predict"],
    "polcomp": ["policy", "predict"],
    "sens": ["visual", "ssensory", "proprio"],
}
KEYS = ["visual", "ssensory", "proprio", "policy", "predict"]


def fresh_weights(sweep, seed, epoch):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main
    from storage import StorageManager

    __main__.Main = Main
    dump = er.storage(sweep, 0, f"parasite_{seed:03d}") / f"{epoch:06d}" / "main.dump.npy"
    params = np.load(dump, allow_pickle=True)[0].params
    assert not params.load_weights
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()):
        controller = Main(params, seed=seed, sm=StorageManager("fresh")).controller
        state = controller.__getstate__()
    return {k: np.array(state[k]) for k in KEYS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100-104")
    p.add_argument("--epoch", type=int, default=1499)
    a = p.parse_args()
    for seed in parse_seeds(a.seeds):
        name = f"parasite_{seed:03d}"
        source = er.storage(a.sweep, 0, name) / f"{a.epoch:06d}" / "weights-parasite.npy"
        yoked = np.load(source, allow_pickle=True)[0]
        fresh = fresh_weights(a.sweep, seed, a.epoch)
        again = fresh_weights(a.sweep, seed, a.epoch)
        assert sorted(yoked) == sorted(KEYS)
        assert all(np.array_equal(fresh[k], again[k]) for k in KEYS), "fresh weights not reproducible"
        for arm, reset in ARMS.items():
            weights = {k: fresh[k] if k in reset else yoked[k] for k in KEYS}
            assert all(weights[k].shape == yoked[k].shape for k in KEYS)
            assert all(np.array_equal(weights[k], fresh[k] if k in reset else yoked[k]) for k in KEYS)
            out = Path(a.out, arm, name, "simulations", name, "storage", f"{a.epoch:06d}")
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "weights-parasite.npy", [weights], allow_pickle=True)
        print(seed, {k: round(float(np.abs(yoked[k] - fresh[k]).mean()), 4) for k in KEYS}, flush=True)


if __name__ == "__main__":
    main()
