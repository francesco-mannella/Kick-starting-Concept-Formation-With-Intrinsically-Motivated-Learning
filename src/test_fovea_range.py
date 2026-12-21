import box2dsim  # noqa: F401
import numpy as np

from params import Parameters
from SMEnv import SMEnv


SMALL = dict(visual_pixels=10, visual_size=100, fovea_range=4.0)
COLOUR = dict(SMALL, visual_gray=False, visual_size=300)


def make(**kw):
    return SMEnv(0, Parameters(obj_stretch_conditions=[1], obj_rotation_conditions=[0.0], **kw))


def visual(env, world=2, steps=12):
    env.reset(world=world)
    out = []
    for _ in range(steps):
        obs = env.step(np.array([0.3, -0.4, 0.5, 0.6, 0.8]))
        out.append(np.array(obs["VISUAL_SENSORS"]).copy())
    return np.array(out)


def test_default_scale():
    env = make()
    assert env.b2d_env.fovea_width == env.b2d_env.fovea_height == 8.0
    assert np.allclose(env.b2d_env.fovea.scale, [8.0 / 24] * 2) and env.b2d_env.fovea.shape == [24, 24]
    env = make(**SMALL)
    assert env.b2d_env.fovea_width == env.b2d_env.fovea_height == 4.0
    assert np.allclose(env.b2d_env.fovea.scale, [0.4, 0.4]) and env.b2d_env.fovea.shape == [10, 10]


def test_doubled_scale():
    env = make(**dict(SMALL, fovea_range=8.0))
    assert np.allclose(env.b2d_env.fovea.scale, [0.8, 0.8]) and env.b2d_env.fovea.shape == [10, 10]
    assert env.reset(world=2)["VISUAL_SENSORS"].shape == (10, 10, 1)


def test_object_looks_smaller():
    old = dict(COLOUR, obj_set="orig", obj_pos_kind=None)
    a, b = visual(make(**old)), visual(make(**dict(old, fovea_range=8.0)))
    covered = lambda v: float((v.min(axis=-1) < 0.99).mean())
    assert not np.array_equal(a, b)
    assert covered(b) < covered(a), (covered(a), covered(b))


def binary(**kw):
    return make(visual_pixels=24, visual_binary=True, visual_gray=False, visual_size=576, fovea_range=8.0, **kw)


def test_binary_retina():
    env = binary()
    assert env.b2d_env.fovea.shape == [24, 24] and np.allclose(env.b2d_env.fovea.scale, [8.0 / 24] * 2)
    assert env.reset(world=1)["VISUAL_SENSORS"].shape == (24, 24, 1)
    v = visual(env, world=1)
    assert set(np.unique(v)) <= {0.0, 1.0} and v.max() == 1.0


def test_binary_retina_draws_only_objects():
    assert visual(binary(), world=4).max() == 0.0


def test_visual_size_must_match():
    for kw in ({"visual_pixels": 10}, {"visual_pixels": 10, "visual_binary": True, "visual_gray": False}, {"visual_size": 100}):
        try:
            make(**kw)
        except ValueError:
            continue
        raise AssertionError(kw)


def gray(visual_encoding="", **kw):
    return make(visual_pixels=24, visual_gray=True, visual_size=576, fovea_range=8.0, visual_encoding=visual_encoding, **kw)


def test_gray_retina_is_luminance_of_colour():
    colour = make(visual_pixels=24, visual_gray=False, visual_size=1728, fovea_range=8.0)
    env = gray()
    for world in (1, 4):
        a, b = visual(colour, world=world), visual(env, world=world)
        assert b.shape[1:] == (24, 24, 1)
        assert np.allclose(b[..., 0], a @ [0.299, 0.587, 0.114])


def test_gray_retina_draws_arm_and_object():
    env = gray()
    env.reset(world=4)
    env.step(np.zeros(5))
    sim = env.b2d_env.sim
    arm = np.array(sim.bodies["Claw12"].worldCenter)
    img = env.b2d_env.fovea.step(arm)
    assert np.isclose(img, 0.7, atol=0.01).any() and np.isclose(img.max(), 1.0)
    env.reset(world=1)
    env.step(np.zeros(5))
    sim = env.b2d_env.sim
    name = env.b2d_env.object_names[0]
    img = env.b2d_env.fovea.step(np.array(sim.bodies[name].worldCenter))
    assert np.isclose(img, 0.114, atol=0.01).any()


def test_gray_excludes_binary():
    try:
        gray(visual_binary=True)
    except ValueError:
        return
    raise AssertionError


def test_encodings_transform_the_gray_retina():
    from box2dsim.envs.Simulator import gabor_image, zscore_image

    plain = visual(gray(), world=1)[..., 0]
    z = visual(gray(visual_encoding="zscore"), world=1)[..., 0]
    g = visual(gray(visual_encoding="gabor"), world=1)[..., 0]
    assert z.shape == g.shape == plain.shape
    assert np.allclose(z, [zscore_image(p) for p in plain])
    assert np.allclose(g, [gabor_image(p) for p in plain])
    assert np.allclose(z.mean((1, 2)), 0.7) and np.allclose(z.std((1, 2)), 0.15)
    assert np.allclose(gabor_image(np.ones((24, 24))), 0) and np.allclose(zscore_image(np.ones((24, 24))), 0.7)


def test_zscore_is_the_default_of_gray_only():
    default = make(visual_pixels=24, visual_size=576, fovea_range=8.0)
    assert np.allclose(visual(default, world=1), visual(gray(visual_encoding="zscore"), world=1))
    for kw in (COLOUR, dict(visual_pixels=24, visual_binary=True, visual_gray=False, visual_size=576)):
        assert np.array_equal(visual(make(**kw), world=1), visual(make(visual_encoding="", **kw), world=1))


if __name__ == "__main__":
    test_default_scale()
    test_doubled_scale()
    test_object_looks_smaller()
    test_binary_retina()
    test_binary_retina_draws_only_objects()
    test_visual_size_must_match()
    test_gray_retina_is_luminance_of_colour()
    test_gray_retina_draws_arm_and_object()
    test_gray_excludes_binary()
    test_encodings_transform_the_gray_retina()
    test_zscore_is_the_default_of_gray_only()
    print("ok")
