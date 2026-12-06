import numpy as np

from Actuator import Actuator
from params import Parameters

BLOCKS = {"touch": (0, 40, 0), "arm": (40, 43, 1), "gripper": (43, 45, 2), "eye": (45, 47, 3)}


def build(split):
    suffix, hidden, blocks = ("v5", 100, (40, 3, 2, 2)) if split else ("v3", 75, (40, 5, 2))
    return Actuator(
        None, np.load(f"data/StoredGripActuatorMap_{suffix}.npy"), None,
        num_inputs=47, num_hidden=hidden, num_outputs=5, encoding="rbf_block", input_norm="block_rms",
        output="tanh", norm_name=f"data/StoredGripActuatorNorm_{suffix}.npz", touch_gain=3.0, input_blocks=blocks,
    )


def test_defaults_unchanged():
    p = Parameters()
    assert not p.grip_posture_split and p.grip_hidden == 75 and p.policy_size == 375


def test_shapes():
    act = build(True)
    assert act.map.shape == (47, 100) and act.params.shape == (100, 5)
    assert act.block_units == 25 and len(act.gain) == 100


def test_block_independence():
    act = build(True)
    rng = np.random.RandomState(0)
    base = rng.rand(47)
    h0 = act.hidden(base)
    for name, (lo, hi, b) in BLOCKS.items():
        x = base.copy()
        x[lo:hi] += rng.rand(hi - lo)
        changed = np.flatnonzero(np.abs(act.hidden(x) - h0) > 1e-12)
        assert changed.size and changed.min() >= 25 * b and changed.max() < 25 * (b + 1), name


def test_block_sums():
    act = build(True)
    h = act.hidden(np.random.RandomState(1).rand(47))
    for b in range(4):
        assert np.isclose(h[25 * b : 25 * (b + 1)].sum(), act.gain[25 * b], atol=1e-5), b


def test_touch_gain_on_first_block():
    act = build(True)
    plain = np.load("data/StoredGripActuatorNorm_v5.npz")["gain_rbf_block"]
    assert np.isclose(act.gain[0], 3.0 * plain[0]) and np.isclose(act.gain[25], plain[1])


def mixed(sides):
    import tempfile
    units = [x * x for x in sides]
    rng = np.random.RandomState(5)
    norm = {"mean": np.zeros(47), "scale": np.ones(47), "gain_rbf_block": np.ones(4), "rbf_sigma": np.ones(4) * 2.0}
    path = tempfile.mkdtemp() + "/norm.npz"
    np.savez(path, **norm)
    act = Actuator(
        None, rng.rand(47, sum(units)), None, num_inputs=47, num_hidden=sum(units), num_outputs=5, encoding="rbf_block",
        input_norm="block_rms", output="tanh", norm_name=path, touch_gain=3.0, input_blocks=(40, 3, 2, 2), block_sides=sides,
    )
    return act, units


def test_uniform_sides_match_default():
    a = build(True)
    b = Actuator(
        None, np.load("data/StoredGripActuatorMap_v5.npy"), None, num_inputs=47, num_hidden=100, num_outputs=5,
        encoding="rbf_block", input_norm="block_rms", output="tanh", norm_name="data/StoredGripActuatorNorm_v5.npz",
        touch_gain=3.0, input_blocks=(40, 3, 2, 2), block_sides=(5, 5, 5, 5),
    )
    x = np.random.RandomState(2).rand(47)
    assert np.array_equal(a.hidden(x), b.hidden(x)) and np.array_equal(a.gain, b.gain)


def test_mixed_sides_shapes_and_blocks():
    act, units = mixed((5, 5, 10, 5))
    off = np.concatenate([[0], np.cumsum(units)])
    assert act.map.shape == (47, 175) and act.params.shape == (175, 5) and len(act.gain) == 175
    rng = np.random.RandomState(3)
    base = rng.rand(47)
    h0 = act.hidden(base)
    for name, (lo, hi, b) in BLOCKS.items():
        assert np.isclose(h0[off[b] : off[b + 1]].sum(), act.gain[off[b]], atol=1e-5), name
        x = base.copy()
        x[lo:hi] += rng.rand(hi - lo)
        changed = np.flatnonzero(np.abs(act.hidden(x) - h0) > 1e-12)
        assert changed.size and changed.min() >= off[b] and changed.max() < off[b + 1], name
    assert np.isclose(act.gain[0], 3.0) and np.isclose(act.gain[off[2]], 1.0)


def test_mixed_sides_wta():
    act, units = mixed((5, 5, 10, 5))
    act.encoding = "wta_block"
    h = act.hidden(np.random.RandomState(4).rand(47))
    assert h.shape == (175,) and np.all(np.isfinite(h))


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
