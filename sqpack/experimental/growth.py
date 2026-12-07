"""Accretion growth: build the packing for n from the packing for n-1.

Crystal growth by deposition: a new particle lands in the largest void of the
(n-1)-packing, then the whole aggregate relaxes under the soft potential and
the box is bisected down to the smallest side at which the relaxed state is
overlap-free.  Walking n -> n+1 through a whole shell k^2 < n < (k+1)^2 turns
the staircase of discrete constructions into a smooth L(n) curve, letting the
packing deform continuously instead of falling back to the grid.
"""
from __future__ import annotations

import math

import numpy as np

from ..soft import relax, finalize, compress


def voids(x, y, L, rng, samples=4000, top=6):
    px = rng.uniform(0.5, L - 0.5, samples); py = rng.uniform(0.5, L - 0.5, samples)
    d = np.full(samples, np.inf)
    for i in range(len(x)):
        d = np.minimum(d, (px - x[i]) ** 2 + (py - y[i]) ** 2)
    order = np.argsort(-d)[:top]
    return list(zip(px[order], py[order]))


def feasible(x, y, t, L_from, L_to, iters=1500):
    f = L_to / L_from
    X, Y, T, E = relax((x - L_from / 2) * f + L_to / 2, (y - L_from / 2) * f + L_to / 2, t, L_to, iters)
    if E < 1e-18:
        ok, LL, X2, Y2 = finalize(X, Y, T)
        if ok:
            return LL, X2, Y2, T
    return None


def grow(x, y, t, L, L_cap, rng, tries=4):
    """insert one square into packing (x,y,t) of side L; return best (L', x, y, t) with L' < L_cap or None."""
    best = None
    for (vx, vy) in voids(x, y, L, rng, top=tries):
        for ang in (0.0, rng.uniform(0, math.pi / 2)):
            X = np.append(x, vx); Y = np.append(y, vy); T = np.append(t, ang)
            lo, hi = L, L_cap - 1e-9
            cur = None
            r = feasible(X, Y, T, L, hi)
            if r is None:
                continue
            cur = r
            for _ in range(10):
                mid = 0.5 * (lo + cur[0])
                if cur[0] - lo < 2e-4:
                    break
                r2 = feasible(cur[1], cur[2], cur[3], cur[0], mid)
                if r2 is None:
                    lo = mid
                else:
                    cur = r2
            if best is None or cur[0] < best[0]:
                best = cur
        if best is not None and best[0] < L + 0.05:
            break
    if best is None:
        return None
    L2, bx, by, bt = compress(best[1], best[2], best[3], best[0], steps=15, delta0=0.005)
    return L2, bx, by, bt
