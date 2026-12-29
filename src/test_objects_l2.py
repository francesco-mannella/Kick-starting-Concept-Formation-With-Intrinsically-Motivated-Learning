import box2dsim  # noqa: F401
import numpy as np

from params import Parameters
from SMEnv import SMEnv

ROT = {0: 0.0, 90: 1.570796}


def make(object_set=None, rot=0):
    kwargs = {"obj_stretch_conditions": [1], "obj_rotation_conditions": [ROT[rot]], "obj_pos_kind": None}
    if object_set is not None:
        kwargs["obj_set"] = object_set
    return SMEnv(0, Parameters(**kwargs))


def bbox(env, world):
    env.reset(world=world)
    body = env.b2d_env.sim.bodies[env.b2d_env.object_names[0]]
    verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
    return np.round(verts.max(0) - verts.min(0), 2), body


def observations(env, world, n=30):
    env.reset(world=world)
    action = np.array([0.3, -0.4, 0.5, 0.6, 0.8])
    return np.array([np.hstack([o["JOINT_POSITIONS"], o["TOUCH_SENSORS"], np.ravel(o["OBJ_POSITION"])])
                     for o in (env.step(action) for _ in range(n))])


def test_default_is_shapes3big():
    from make_shapes3big_worlds import SHAPES, corners

    p = Parameters()
    assert p.obj_set == "shapes3big" and p.obj_rot_kind == {"triangle": 112.5}
    assert p.obj_pos_kind == {"triangle": [14.69, 10.76], "disc": [15.63, 13.41], "square": [16.62, 8.94]}
    for rot in p.obj_rotation_conditions:
        for stretch in (1.0, 1.05):
            env = SMEnv(0, Parameters(obj_rotation_conditions=[rot], obj_stretch_conditions=[stretch]))
            for world, (name, shape) in enumerate(SHAPES.items(), 1):
                env.reset(world=world)
                assert env.b2d_env.object_names == [name]
                body = env.b2d_env.sim.bodies[name]
                a = rot + np.radians(112.5 if name == "triangle" else 0)
                want = corners(*shape) * [stretch, 1 / stretch] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + p.obj_pos_kind[name]
                got = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
                dist = np.linalg.norm(got[:, None] - want[None], axis=-1)
                assert body.type == 0 and len(got) == shape[2] and dist.min(0).max() < 1e-3 and dist.min(1).max() < 1e-3, (name, rot, stretch)
                assert env.get_b2d_state()["rot"] == rot


def test_shapes3big_pickle():
    import pickle

    env = SMEnv(0, Parameters())
    copy = pickle.loads(pickle.dumps(env))
    for world in (1, 2, 3):
        env.reset(world=world), copy.reset(world=world)
        assert copy.b2d_env.object_names == env.b2d_env.object_names and np.allclose(copy.get_b2d_state()["pos"], env.get_b2d_state()["pos"])


def test_l2_polygons():
    for rot, plate, bar in ((0, [6.5, 2.5], [0.5, 6.0]), (90, [2.5, 6.5], [6.0, 0.5])):
        env = make("l2", rot)
        assert bbox(env, 2)[0].tolist() == plate
        assert bbox(env, 3)[0].tolist() == bar


def test_l2_bodies_and_context_one():
    env = make("l2")
    assert bbox(env, 2)[1].type == 2 and bbox(env, 3)[1].type == 2 and bbox(env, 1)[1].type == 0
    assert bbox(env, 1)[0].tolist() == bbox(make("orig"), 1)[0].tolist()
    assert np.array_equal(observations(make("l2"), 1), observations(make("orig"), 1))


def test_position_per_kind():
    pos = {"still": [10.7, 9.3], "movable": [14.0, 6.0], "controllable": [14.0, 12.0]}
    env = SMEnv(0, Parameters(obj_set="orig", obj_pos_kind=pos, obj_stretch_conditions=[1], obj_rotation_conditions=[0.0]))
    for world, name in ((1, "still"), (2, "movable"), (3, "controllable")):
        env.reset(world=world)
        centre = env.b2d_env.sim.bodies[name].position
        assert abs(centre[0] - pos[name][0]) < 0.05 and abs(centre[1] - pos[name][1]) < 0.05, (name, centre)


def test_triangle_design():
    pos = {"still": [7.0, 12.0], "movable": [10.7, 9.3], "controllable": [14.0, 4.0]}
    for stretch, rot in ((1, 0.0), (2, 1.570796)):
        env = SMEnv(0, Parameters(obj_set="tri", obj_pos_kind=pos, obj_stretch_conditions=[stretch], obj_rotation_conditions=[rot]))
        boxes = []
        for world, name in ((1, "still"), (2, "movable"), (3, "controllable")):
            env.reset(world=world)
            body = env.b2d_env.sim.bodies[name]
            verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
            boxes.append(np.round(verts.max(0) - verts.min(0), 2).tolist())
            assert len(body.fixtures[0].shape.vertices) == 3, name
            assert abs(body.position[0] - pos[name][0]) < 0.05 and abs(body.position[1] - pos[name][1]) < 0.05
            assert body.type == (0 if name == "still" else 2), (name, body.type)
        assert boxes[0] == boxes[1] == boxes[2], boxes


def test_mix_design():
    pos = {"still": [14.0, 12.0], "movable": [7.0, 12.0], "controllable": [14.0, 4.0]}
    sizes = {}
    for stretch, rot in ((1, 0.0), (2, 1.570796)):
        env = SMEnv(0, Parameters(obj_set="mix", obj_pos_kind=pos, obj_stretch_conditions=[stretch], obj_rotation_conditions=[rot]))
        for world, name, nverts in ((1, "still", 4), (2, "movable", 3), (3, "controllable", 3)):
            env.reset(world=world)
            body = env.b2d_env.sim.bodies[name]
            assert len(body.fixtures[0].shape.vertices) == nverts, (name, len(body.fixtures[0].shape.vertices))
            assert abs(body.position[0] - pos[name][0]) < 0.05 and abs(body.position[1] - pos[name][1]) < 0.05
            assert body.type == (0 if name == "still" else 2), (name, body.type)
            verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
            sizes[(stretch, name)] = np.round(verts.max(0) - verts.min(0), 2).tolist()
    assert sizes[(1, "still")] == [4.8, 2.1] and sizes[(1, "controllable")] == [4.0, 4.0] and sizes[(1, "movable")] == [7.74, 7.84], sizes


def test_mixg_design():
    pos = {"still": [14.0, 12.0], "movable": [7.0, 12.0], "controllable": [11.3, 3.2]}
    for stretch, rot in ((1, 0.0), (2, 1.570796)):
        env = SMEnv(0, Parameters(obj_set="mixg", obj_pos_kind=pos, obj_stretch_conditions=[stretch], obj_rotation_conditions=[rot]))
        sizes = {}
        for world, name in ((1, "still"), (2, "movable"), (3, "controllable")):
            env.reset(world=world)
            body = env.b2d_env.sim.bodies[name]
            assert abs(body.position[0] - pos[name][0]) < 0.05 and abs(body.position[1] - pos[name][1]) < 0.05
            assert body.type == (0 if name == "still" else 2), (name, body.type)
            verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
            sizes[name] = np.round(verts.max(0) - verts.min(0), 2).tolist()
        if stretch == 1:
            assert sizes["controllable"] == [3.2, 3.2] and sizes["still"] == [4.8, 2.1] and sizes["movable"] == [7.74, 7.84], sizes


def test_grasp3_design():
    pos = {"still": [10.0, 8.0], "movable": [12.0, 5.0], "controllable": [14.0, 11.0]}
    widths = {"still": 1.5, "movable": 3.0, "controllable": 5.0}
    env = SMEnv(0, Parameters(obj_set="grasp3", obj_pos_kind=pos, obj_stretch_conditions=[1], obj_rotation_conditions=[0.0],
                              visual_pixels=24, visual_binary=True, visual_gray=False, visual_size=576, fovea_range=8.0))
    nverts, colors, pixels = set(), set(), []
    for world, name in ((1, "still"), (2, "movable"), (3, "controllable")):
        env.reset(world=world)
        body = env.b2d_env.sim.bodies[name]
        verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
        assert body.type == 0, (name, body.type)
        assert np.round(verts.max(0) - verts.min(0), 2).tolist() == [widths[name]] * 2, (name, verts)
        assert abs(body.position[0] - pos[name][0]) < 0.05 and abs(body.position[1] - pos[name][1]) < 0.05
        nverts.add(len(body.fixtures[0].shape.vertices))
        colors.add(tuple(body.color))
        img = env.b2d_env.fovea.step(pos[name])
        rows, cols = np.where(img[..., 0] > 0)
        extent = (np.ptp(rows) + 1, np.ptp(cols) + 1)
        ideal = widths[name] / (8.0 / 24)
        assert img.shape == (24, 24, 1) and extent[0] == extent[1] and abs(extent[0] - ideal) <= 2, (name, extent, ideal)
        pixels.append(int(img.sum()))
    assert len(nverts) == 1 and len(colors) == 1, (nverts, colors)
    assert pixels == sorted(pixels) and len(set(pixels)) == 3, pixels


def test_grasp3_rotations_share_one_position():
    pos = {"still": [14.0, 6.0], "movable": [14.0, 6.0], "controllable": [14.0, 6.0]}
    for deg in (0.0, 22.5, 45.0):
        rot = np.radians(deg)
        env = SMEnv(0, Parameters(obj_set="grasp3", obj_pos_kind=pos, obj_stretch_conditions=[1], obj_rotation_conditions=[rot]))
        for world, name, width in ((1, "still", 1.5), (2, "movable", 3.0), (3, "controllable", 5.0)):
            env.reset(world=world)
            body = env.b2d_env.sim.bodies[name]
            verts = np.array([body.transform * v for v in body.fixtures[0].shape.vertices])
            extent = verts.max(0) - verts.min(0)
            expected = width * (abs(np.cos(rot)) + abs(np.sin(rot)))
            assert body.type == 0 and np.allclose(extent, expected, atol=0.02), (deg, name, extent, expected)
            assert abs(body.position[0] - 14.0) < 0.05 and abs(body.position[1] - 6.0) < 0.05, (deg, name, body.position)


if __name__ == "__main__":
    test_grasp3_rotations_share_one_position()
    test_grasp3_design()
    test_mixg_design()
    test_mix_design()
    test_triangle_design()
    test_position_per_kind()
    test_default_is_shapes3big()
    test_shapes3big_pickle()
    test_l2_polygons()
    test_l2_bodies_and_context_one()
    print("ok")
