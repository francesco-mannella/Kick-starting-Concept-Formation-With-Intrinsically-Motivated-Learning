from types import SimpleNamespace

import numpy as np

from SMMain import lr_bump

P = SimpleNamespace(base_lr=0.005, max_lr=1.0, lr_peak_c=0.27, lr_peak_start=0.56, lr_peak_tail=0.2)


def lr_at(c):
    return lr_bump(np.asarray((1 - np.asarray(c, float)) ** 2), P)


def test_anchor_points():
    assert np.isclose(lr_at(0.0), 0.005 + 0.995 * 0.56)
    assert np.isclose(lr_at(0.27), 1.0)
    assert np.isclose(lr_at(1.0), 0.005)


def test_monotone_sides():
    c = np.linspace(0, 1, 1001)
    y = lr_at(c)
    assert (np.diff(y[c <= 0.27]) >= 0).all() and (np.diff(y[c >= 0.27]) <= 0).all()


def test_shape_follows_sketch():
    assert np.allclose(lr_at([0.5, 0.8]), [0.39, 0.063], atol=0.01)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
