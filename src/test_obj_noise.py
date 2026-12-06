from types import SimpleNamespace

import numpy as np

from SMMain import Main

BASE = {"stretch_conditions": [1], "rotation_conditions": [0.392699], "pos": [6.2, 16.14]}


def make(sr, ss, seed=100):
    return SimpleNamespace(seed=seed, obj_params_space=[BASE], params=SimpleNamespace(obj_rot_noise_deg=sr, obj_stretch_noise=ss))


def draw(m, epoch, episode):
    return Main.train_obj_params(m, np.zeros(10, int), epoch, episode)


def test_off_returns_nominal():
    assert draw(make(0, 0), 3, 5) is BASE


def test_noise_is_reproducible_and_varies():
    m = make(5, 0.05)
    a, b = draw(m, 3, 5), draw(m, 3, 5)
    assert a == b and a["pos"] == BASE["pos"]
    assert draw(m, 3, 6) != a and draw(m, 4, 5) != a
    rots = [draw(m, e, 0)["rotation_conditions"][0] for e in range(500)]
    assert abs(np.mean(rots) - 0.392699) < 0.01 and abs(np.degrees(np.std(rots)) - 5) < 0.5
    strs = [draw(m, e, 0)["stretch_conditions"][0] for e in range(500)]
    assert abs(np.std(strs) - 0.05) < 0.01
