import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqpack.validate import check_puzzle, fmt, grid_ceiling
from sqpack.polycrystal import generate, best_count, R2


def test_touching_axis_squares_ok():
    ok, L, g, _ = check_puzzle([0.5, 1.5], [0.5, 0.5], [0.0, 0.0])
    assert ok and abs(L - 2) < 1e-12


def test_overlap_detected():
    ok, *_ = check_puzzle([0.5, 1.5 - 1e-9], [0.5, 0.5], [0.0, 0.0])
    assert not ok


def test_rotated_overlap_detected():
    # diamond centred 1.2 away from an axis square overlaps it (needs 0.5+0.7071)
    ok, *_ = check_puzzle([0.5, 1.7], [0.5, 0.5], [0.0, math.pi / 4])
    assert not ok
    ok, *_ = check_puzzle([0.5, 1.5 + 1 / R2 - 0.5 + 1e-9], [0.5, 0.5], [0.0, math.pi / 4])
    assert ok


def test_exact_stage_from_strings():
    xs, ys, an = [0.5, 1.5], [0.5, 0.5], [0.0, 0.0]
    strs = [(fmt(a), fmt(b), fmt(c)) for a, b, c in zip(xs, ys, an)]
    ok, *_ = check_puzzle(xs, ys, an, strs)
    assert ok


def test_grid_ceiling():
    assert grid_ceiling(4) == 0.0
    assert abs(grid_ceiling(5) - (3 / math.sqrt(5) - 1)) < 1e-15


def _construct(s):
    c = best_count(s + 1e-9, 10)
    return c[0], generate(s + 1e-9, *c[1:])


def test_reproduces_goebel_and_classics():
    known = {5: 2 + 1 / R2, 10: 3 + 1 / R2, 27: 5 + 1 / R2, 28: 3 + 2 * R2, 40: 4 + 2 * R2,
             65: 5 + 5 / R2, 66: 3 + 4 * R2, 85: 5.5 + 3 * R2, 89: 5 + 7 / R2}
    for n, s in known.items():
        cnt, sq = _construct(s)
        assert cnt >= n, (n, cnt)
        assert len(sq) == cnt
        xs, ys, an = zip(*sq)
        f = 1 + 2e-10  # same dilation as the submission writer
        ok, L, *_ = check_puzzle([v * f for v in xs], [v * f for v in ys], an, exact=False)
        assert ok and L <= s + 1e-8, (n, L, s)
