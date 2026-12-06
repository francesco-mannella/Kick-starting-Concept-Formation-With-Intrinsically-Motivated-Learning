from itertools import chain, cycle, repeat
from types import SimpleNamespace

import numpy as np

from SMMain import Main


def fake(block, seed=100):
    return SimpleNamespace(params=SimpleNamespace(batch_size=18, context_block_epochs=block), seed=seed, obj_params_space=[{}, {}, {}])


def cells(m, epochs):
    out = []
    for e in range(epochs):
        c, p = Main.batch_conditions(m, e)
        assert len(set(c)) == 1 and len(set(p)) == 1
        out.append((c[0] - 1) * 3 + p[0])
    return np.array(out)


def test_mixed_is_unchanged():
    c, p = Main.batch_conditions(fake(0), 37)
    gen = cycle(chain.from_iterable(repeat(x, 3) for x in range(3)))
    assert np.array_equal(c, (np.arange(18) % 3) + 1)
    assert np.array_equal(p, [next(gen) for _ in range(18)])


def test_blocks_constant_and_switch_without_repeat():
    seq = cells(fake(10), 300)
    blocks = seq.reshape(30, 10)
    assert (blocks == blocks[:, :1]).all()
    assert (np.diff(blocks[:, 0]) != 0).all()
    assert set(seq) == set(range(9))


def test_seeded():
    assert np.array_equal(cells(fake(10, 100), 200), cells(fake(10, 100), 200))
    assert not np.array_equal(cells(fake(10, 100), 200), cells(fake(10, 101), 200))


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
