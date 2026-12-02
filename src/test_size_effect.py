import numpy as np

from size_effect import TERMS, analyze_seed, base_tag, cell_transfer, decompose, pc1

CTX = np.repeat([1, 2, 3], 60)
ROT0 = np.tile(np.repeat([0.0, 0.393, 0.785], 20), 3)
Z, R = CTX - 1, np.tile(np.repeat([0, 1, 2], 20), 3)


def synthetic(size_gain, seed=0):
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, 20)
    axis = np.array([0.6, 0.1, 0.5, 0.5, 0.35])
    axis /= np.linalg.norm(axis)
    score = 2.0 * t[None, :] + size_gain * (Z[:, None] - 1.0) + 0.3 * rng.randn(180, 1) + 0.1 * rng.randn(180, 20)
    return score[..., None] * axis + 0.02 * rng.randn(180, 20, 5)


def test_shares_sum_to_one():
    y, _, _ = pc1(synthetic(1.0))
    shares = decompose(y, Z, R)
    assert set(shares) == set(TERMS) and np.isclose(sum(shares.values()), 1.0)


def test_planted_size_effect_is_recovered():
    out = analyze_seed(synthetic(1.0), CTX, ROT0, 200, np.random.default_rng(0))
    assert out["size_total"] > 0.15 and out["p_size"] < 0.01 and out["excess"] > 0.1 and out["monotone"] == 1


def test_no_size_effect_is_not_flagged():
    ps = [analyze_seed(synthetic(0.0, s), CTX, ROT0, 200, np.random.default_rng(s))["p_size"] for s in range(1, 9)]
    assert np.mean(np.array(ps) < 0.05) <= 0.25


def test_time_drift_goes_to_time_term():
    y, _, _ = pc1(synthetic(0.0))
    shares = decompose(y, Z, R)
    assert shares["time"] > 0.5 and shares["size"] < 0.05


def cells(z_map=(0, 1, 2), r_map=(0, 1, 2), seed=0, gain=1.0):
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, 20)
    size_axis, rot_axis = np.array([0.7, 0.1, 0.5, 0.4, 0.3]), np.array([0.1, 0.8, -0.3, 0.2, 0.4])
    zz, rr = np.array(z_map)[Z], np.array(r_map)[R]
    score = 2.0 * t[None, :, None] + gain * (zz[:, None, None] - 1.0) * size_axis + gain * (rr[:, None, None] - 1.0) * rot_axis
    return score + 0.25 * rng.randn(180, 20, 5)


def test_cti_intact_is_one():
    out = cell_transfer(cells(), CTX, ROT0, None, n_perm=100)
    assert np.isclose(out["cti"], 1.0) and out["acc_ref"] > 0.5 and out["p_cell"] < 0.01


def test_cti_unstructured_run_is_near_zero():
    out = cell_transfer(cells(), CTX, ROT0, cells(gain=0.0, seed=5), n_perm=100)
    assert out["cti"] < 0.3 and out["size_ret"] < 0.3


def test_cti_drops_when_size_and_rotation_mapping_is_permuted():
    same = cell_transfer(cells(), CTX, ROT0, cells(seed=7), n_perm=100)
    scrambled = cell_transfer(cells(), CTX, ROT0, cells(z_map=(1, 2, 0), r_map=(2, 0, 1), seed=7), n_perm=100)
    assert same["cti"] > 0.8 and scrambled["cti"] < 0.3 and scrambled["size_ret"] < 0.3 and scrambled["rot_ret"] < 0.3


def test_base_tag_maps_controls_to_intact():
    assert [base_tag(t) for t in ("smin_shuf", "p19sig1_const", "s16_ep0", "s17PE", "smin")] == ["smin", "p19sig1", "s16", "s17PE", "smin"]


def test_pc1_sign_is_fixed():
    d = synthetic(1.0)
    for sign in (1, -1):
        _, _, v = pc1(sign * d)
        assert v[np.argmax(np.abs(v))] > 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
