import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqpack.soft import energy_grad, neighbour_pairs, compress


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    n = 6
    x = rng.uniform(0.6, 2.4, n); y = rng.uniform(0.6, 2.4, n); t = rng.uniform(0, 1.2, n)
    v = np.concatenate([x, y, t])
    pairs = neighbour_pairs(x, y, 3.0)
    E, g = energy_grad(v, pairs, 2.6, 1.0)
    assert E > 0
    h = 1e-7
    for k in range(3 * n):
        vp = v.copy(); vp[k] += h
        vm = v.copy(); vm[k] -= h
        fd = (energy_grad(vp, pairs, 2.6, 1.0)[0] - energy_grad(vm, pairs, 2.6, 1.0)[0]) / (2 * h)
        assert abs(fd - g[k]) < 1e-4 * max(1.0, abs(g[k])), (k, fd, g[k])


def test_compress_never_returns_invalid():
    from sqpack.validate import check_puzzle
    x = np.array([0.5, 1.5, 0.5]); y = np.array([0.5, 0.5, 1.5]); t = np.zeros(3)
    L, X, Y, T = compress(x * 1.01, y * 1.01, t, 2.02, steps=10)
    ok, LL, *_ = check_puzzle(X, Y, T, exact=False)
    assert ok and LL <= 2.02 + 1e-12 and L >= 2.0 - 1e-9
