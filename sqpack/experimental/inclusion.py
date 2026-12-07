"""Grain-inclusion seeds: a rotated crystallite embedded in an axis-aligned frame.

Near a perfect square number the lattice has almost no room for a
45-degree grain boundary.  The best packings there look like a metal with a
recrystallised grain: an axis-aligned frame of thickness f touching the walls
and, inside, a grain rotated by about 20-30 degrees.  A rotated grain packs
the interior with fewer 'wasted' corridors than an axis grid whose period
does not divide the free width.  We build such seeds geometrically and let the
soft-to-rigid relaxation remove the residual overlaps.
"""
from __future__ import annotations

import math

import numpy as np

from ..soft import relax, finalize, compress


def frame(L, f):
    """axis squares in a frame of thickness f; bottom/left anchored at 0,
    top/right anchored at L.  Returns list of (x, y)."""
    pts = []
    F = int(math.floor(L + 1e-9))
    for r in range(f):
        for i in range(F):
            pts.append((i + 0.5, r + 0.5))              # bottom rows
            pts.append((L - i - 0.5, L - r - 0.5))      # top rows
    for c in range(f):
        for j in range(f, F - f):
            pts.append((c + 0.5, L - j - 0.5))          # left columns
            pts.append((L - c - 0.5, j + 0.5))          # right columns
    return pts


def grain(x0, x1, y0, y1, th, ox, oy):
    c, s = math.cos(th), math.sin(th)
    e = 0.5 * (abs(c) + abs(s))
    pts = []
    W = x1 - x0; H = y1 - y0
    R = int(W + H) + 3
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for u in range(-R, R + 1):
        for v in range(-R, R + 1):
            px = cx + (u + ox) * c - (v + oy) * s
            py = cy + (u + ox) * s + (v + oy) * c
            if x0 + e - 0.02 <= px <= x1 - e + 0.02 and y0 + e - 0.02 <= py <= y1 - e + 0.02:
                pts.append((px, py))
    return pts, e


def seed(n, L, f, th, ox, oy, rng):
    fr = frame(L, f)
    g, e = grain(f, L - f, f, L - f, th, ox, oy)
    xs = [p[0] for p in fr] + [p[0] for p in g]
    ys = [p[1] for p in fr] + [p[1] for p in g]
    ts = [0.0] * len(fr) + [th] * len(g)
    m = len(xs)
    if m < n:
        return None
    if m > n:  # remove grain squares first (random), keep the frame
        idx_g = np.arange(len(fr), m)
        drop = rng.choice(idx_g, m - n, replace=False) if m - n <= len(idx_g) else None
        if drop is None:
            return None
        keep = np.setdiff1d(np.arange(m), drop)
    else:
        keep = np.arange(m)
    return np.array(xs)[keep], np.array(ys)[keep], np.array(ts)[keep]


def try_inclusion(n, L_target, tries=40, seed_=0, frames=(1, 2, 3), angles=None):
    rng = np.random.default_rng(seed_)
    angles = angles or [math.radians(a) for a in range(14, 36, 2)]
    for _ in range(tries):
        f = int(rng.choice(frames)); th = float(rng.choice(angles))
        s = seed(n, L_target, f, th, rng.random(), rng.random(), rng)
        if s is None:
            continue
        x, y, t = s
        t = t + rng.normal(0, 0.01, len(t))
        X, Y, T, E = relax(x, y, t, L_target, 1500)
        if E < 1e-18:
            ok, LL, X2, Y2 = finalize(X, Y, T)
            if ok:
                return LL, X2, Y2, T
    return None


def overfill_seed(n, L, f, th, ox, oy, rng, margin=0.25):
    fr = frame(L, f)
    g, e = grain(f - margin, L - f + margin, f - margin, L - f + margin, th, ox, oy)
    pts = fr + g
    ts = [0.0] * len(fr) + [th] * len(g)
    m = len(pts)
    if m < n:
        # add random tilted squares in the interior
        for _ in range(n - m):
            pts.append((rng.uniform(f + 0.5, L - f - 0.5), rng.uniform(f + 0.5, L - f - 0.5))); ts.append(th)
        m = n
    keep = np.arange(m)
    if m > n:
        drop = rng.choice(np.arange(len(fr), m), m - n, replace=False)
        keep = np.setdiff1d(keep, drop)
    P = np.array(pts)[keep]; T = np.array(ts)[keep]
    return P[:, 0], P[:, 1], T


def anneal_inclusion(n, L_best, k_tries=8, seed_=0, frames=(1, 2), angles_deg=(18, 22, 25, 28, 32)):
    """overfilled grain seed -> relax in a roomy box -> soft compression."""
    rng = np.random.default_rng(seed_)
    best = (L_best, None)
    for _ in range(k_tries):
        f = int(rng.choice(frames)); th = math.radians(float(rng.choice(angles_deg)))
        L0 = L_best
        x, y, t = overfill_seed(n, L0, f, th, rng.random(), rng.random(), rng)
        Lr = L0 + 0.6
        sc = Lr / L0
        X, Y, T, E = relax(x * sc, y * sc, t + rng.normal(0, 0.02, n), Lr, 2000)
        if E > 1e-18:
            continue
        ok, LL, X2, Y2 = finalize(X, Y, T)
        if not ok:
            continue
        L, bx, by, bt = compress(X2, Y2, T, LL, steps=60, delta0=0.05)
        if L < best[0]:
            best = (L, (bx, by, bt))
    return best
