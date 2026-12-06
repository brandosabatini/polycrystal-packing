"""Two-level "trigger" validator, mirroring the competition metric.

Level 1 (L1, fast): parse every coordinate exactly as the metric would (the
15-decimal string written to CSV, re-read as float64), build float64 corners
and run a Separating Axis Theorem (SAT) test on candidate pairs found with a
uniform spatial hash.

Level 2 (HLT, exact): every pair whose float64 separation is below a small
threshold (touching or nearly touching) is re-checked with 60-digit mpmath
arithmetic, so a packing is only accepted if it is non-overlapping in exact
arithmetic *and* in float64.

Score per puzzle: L/sqrt(n) - 1 where L is the side of the axis-aligned
bounding square of all squares.  Missing / invalid puzzles are charged the
grid ceiling ceil(sqrt(n))/sqrt(n) - 1.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

try:
    import mpmath as mp
    mp.mp.dps = 60
except ImportError:  # pragma: no cover
    mp = None

HALF = 0.5
NEAR = 1e-11  # float64 corner error is ~1e-14; anything closer goes to the exact (HLT) stage


def grid_ceiling(n: int) -> float:
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0


def fmt(v: float) -> str:
    """Plain decimal literal with 15 decimals (what we write to the CSV)."""
    s = f"{v:.15f}"
    return "0.000000000000000" if s in ("-0.000000000000000",) else s


def corners(x, y, a):
    """float64 corners, shape (k,4,2)."""
    x = np.asarray(x, float); y = np.asarray(y, float); a = np.asarray(a, float)
    c, s = np.cos(a), np.sin(a)
    out = np.empty((len(x), 4, 2))
    for k, (dx, dy) in enumerate(((-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF))):
        out[:, k, 0] = x + dx * c - dy * s
        out[:, k, 1] = y + dx * s + dy * c
    return out


def side_length(x, y, a) -> float:
    C = corners(x, y, a)
    return float(max(C[:, :, 0].max() - C[:, :, 0].min(), C[:, :, 1].max() - C[:, :, 1].min()))


def _sat_gap(Pa, Pb, aa, ab):
    """Largest separation along the 4 edge normals (>0 separated, <=0 touching/overlap)."""
    best = -np.inf
    for ang in (aa, ab):
        for nx, ny in ((math.cos(ang), math.sin(ang)), (-math.sin(ang), math.cos(ang))):
            pa = Pa[:, 0] * nx + Pa[:, 1] * ny
            pb = Pb[:, 0] * nx + Pb[:, 1] * ny
            g = max(pb.min() - pa.max(), pa.min() - pb.max())
            best = max(best, g)
    return best


def _sat_gap_exact(sa, sb):
    """Exact (60-digit) SAT separation from decimal strings (x, y, angle)."""
    def corn(t):
        x, y, a = (mp.mpf(v) for v in t)
        c, s = mp.cos(a), mp.sin(a)
        return [(x + dx * c - dy * s, y + dx * s + dy * c)
                for dx, dy in ((-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF))], a
    A, aa = corn(sa); B, ab = corn(sb)
    best = mp.mpf("-inf")
    for ang in (aa, ab):
        for nx, ny in ((mp.cos(ang), mp.sin(ang)), (-mp.sin(ang), mp.cos(ang))):
            pa = [p[0] * nx + p[1] * ny for p in A]
            pb = [p[0] * nx + p[1] * ny for p in B]
            best = max(best, min(pb) - max(pa), min(pa) - max(pb))
    return best


from numba import njit


@njit(cache=True)
def _l1_pairs(xs, ys, angs, near):
    """float64 SAT over all pairs with intersecting circumcircles (sorted sweep on x).
    Returns (min_gap, array of pair indices with gap < near)."""
    n = xs.shape[0]
    order = np.argsort(xs)
    C = np.empty((n, 4, 2))
    for i in range(n):
        c = math.cos(angs[i]); s_ = math.sin(angs[i])
        k = 0
        for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            C[i, k, 0] = xs[i] + dx * c - dy * s_
            C[i, k, 1] = ys[i] + dx * s_ + dy * c
            k += 1
    min_gap = 1e300
    out = []
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if xs[j] - xs[i] > 1.4142135624:
                break
            ddx = xs[i] - xs[j]; ddy = ys[i] - ys[j]
            if ddx * ddx + ddy * ddy >= 2.0 + 1e-9:
                continue
            best = -1e300
            for q in range(2):
                ang = angs[i] if q == 0 else angs[j]
                for m in range(2):
                    if m == 0:
                        nx = math.cos(ang); ny = math.sin(ang)
                    else:
                        nx = -math.sin(ang); ny = math.cos(ang)
                    amin = 1e300; amax = -1e300; bmin = 1e300; bmax = -1e300
                    for k in range(4):
                        pa = C[i, k, 0] * nx + C[i, k, 1] * ny
                        pb = C[j, k, 0] * nx + C[j, k, 1] * ny
                        amin = min(amin, pa); amax = max(amax, pa)
                        bmin = min(bmin, pb); bmax = max(bmax, pb)
                    g = max(bmin - amax, amin - bmax)
                    if g > best:
                        best = g
            if best < min_gap:
                min_gap = best
            if best < near:
                out.append((i, j))
    res = np.empty((len(out), 2), np.int64)
    for k in range(len(out)):
        res[k, 0] = out[k][0]; res[k, 1] = out[k][1]
    return min_gap, res


def check_puzzle(xs, ys, angs, strs=None, exact=True):
    """Return (ok, L, min_gap, n_exact_checks). strs: list of (x,y,a) strings."""
    n = len(xs)
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); angs = np.asarray(angs, float)
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(angs))):
        return False, math.inf, -math.inf, 0
    C = corners(xs, ys, angs)
    L = float(max(C[:, :, 0].max() - C[:, :, 0].min(), C[:, :, 1].max() - C[:, :, 1].min()))
    min_gap, pairs = _l1_pairs(xs, ys, angs, NEAR)
    if n == 1:
        min_gap = math.inf
    if min_gap < -1e-12:
        return False, L, min_gap, 0
    n_exact = 0
    for i, j in pairs:
        n_exact += 1
        if not (exact and strs is not None and mp is not None):
            if min_gap < 0:
                return False, L, min_gap, n_exact
            continue
        if _sat_gap_exact(strs[i], strs[j]) < 0:
            return False, L, min_gap, n_exact
    return True, L, min_gap, n_exact


def read_submission(path):
    """{n: (xs, ys, angs, strs)} exactly as parsed from the CSV."""
    data = defaultdict(lambda: ([], [], [], [], []))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            d = data[n]
            d[0].append(float(row["x"])); d[1].append(float(row["y"])); d[2].append(float(row["angle"]))
            d[3].append((row["x"], row["y"], row["angle"])); d[4].append(int(row["square_id"]))
    return data


def score_submission(path, exact=True, verbose=False):
    data = read_submission(path)
    total = 0.0
    per = {}
    for n in range(1, 1001):
        if n in data:
            xs, ys, angs, strs, ids = data[n]
            if len(xs) != n or sorted(ids) != list(range(n)):
                ok, L = False, math.inf
            else:
                ok, L, _, _ = check_puzzle(xs, ys, angs, strs, exact=exact)
            sc = L / math.sqrt(n) - 1.0 if ok else grid_ceiling(n)
            if not ok and verbose:
                print(f"n={n}: INVALID -> grid ceiling")
        else:
            sc = grid_ceiling(n)
        per[n] = sc
        total += sc
    return total, per


if __name__ == "__main__":
    import sys
    t, per = score_submission(sys.argv[1], verbose=True)
    print(f"score = {t:.10f}")
