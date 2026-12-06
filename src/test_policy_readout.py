from types import SimpleNamespace

import numpy as np
import torch

from SMController import SMController

W = np.random.RandomState(0).randn(100, 7).astype(np.float32)


def read(sigma, points):
    obj = SimpleNamespace(params=SimpleNamespace(policy_readout_sigma=sigma), stm_a=SimpleNamespace(output_size=100, kernel=torch.tensor(W.T)))
    return SMController.readout_policies(obj, np.asarray(points, float))


def test_small_sigma_returns_prototype():
    assert np.allclose(read(0.1, [[3, 4], [9, 0]]), W[[34, 90]], atol=1e-4)


def test_sigma_gives_normalised_gaussian_mean():
    g = np.stack([np.arange(100) // 10, np.arange(100) % 10], 1)
    w = np.exp(-0.5 * ((g - [5, 5]) ** 2).sum(1) / 0.8**2)
    pol = read(0.8, [[5, 5]])[0]
    assert np.allclose(pol, (w / w.sum()) @ W, atol=1e-4)
    assert np.linalg.norm(pol - W[55]) > 0.1
