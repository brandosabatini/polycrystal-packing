"""Granular-jamming optimiser: isobaric (NPT) hard-particle Monte Carlo.

Squares are hard particles: a move is accepted only if it creates no overlap
(exact SAT test), so every state visited is a valid packing.  The container
side L is a dynamical variable coupled to an external pressure P; raising P
slowly (an annealing schedule in 'pressure' instead of temperature) drives the
system from a dilute fluid through a glassy regime into a jammed solid, the
same protocol used to compress hard-polygon colloids in soft-matter physics.
Rotational freedom lets the system discover tilted motifs (e.g. the 40-degree
squares in the best known n=11 packing) that pure lattice constructions miss.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

GAP = 1e-12  # minimum accepted separation (hard-core margin)


@njit(cache=True)
def _overlap(x1, y1, t1, x2, y2, t2):
    dx = x2 - x1; dy = y2 - y1
    if dx * dx + dy * dy >= 2.0:
        return False
    if dx * dx + dy * dy < 1.0 - 1e-12:
        return True
    for k in range(2):
        a = t1 if k == 0 else t2
        for m in range(2):
            if m == 0:
                nx = math.cos(a); ny = math.sin(a)
            else:
                nx = -math.sin(a); ny = math.cos(a)
            # projection half-widths of each square onto axis n
            c1 = math.cos(t1); s1 = math.sin(t1)
            c2 = math.cos(t2); s2 = math.sin(t2)
            h1 = 0.5 * (abs(c1 * nx + s1 * ny) + abs(-s1 * nx + c1 * ny))
            h2 = 0.5 * (abs(c2 * nx + s2 * ny) + abs(-s2 * nx + c2 * ny))
            d = abs(dx * nx + dy * ny)
            if d >= h1 + h2 + GAP:
                return False
    return True


@njit(cache=True)
def _half_extent(t):
    return 0.5 * (abs(math.cos(t)) + abs(math.sin(t)))


@njit(cache=True)
def _valid_one(i, xi, yi, ti, x, y, t, L):
    e = _half_extent(ti)
    if xi < e - 1e-15 or xi > L - e + 1e-15 or yi < e - 1e-15 or yi > L - e + 1e-15:
        return False
    for j in range(x.shape[0]):
        if j != i and _overlap(xi, yi, ti, x[j], y[j], t[j]):
            return False
    return True


@njit(cache=True)
def _valid_all(x, y, t, L):
    n = x.shape[0]
    for i in range(n):
        e = _half_extent(t[i])
        if x[i] < e or x[i] > L - e or y[i] < e or y[i] > L - e:
            return False
        for j in range(i + 1, n):
            if _overlap(x[i], y[i], t[i], x[j], y[j], t[j]):
                return False
    return True


@njit(cache=True)
def npt_compress(x, y, t, L, sweeps, P0, P1, seed, rot=True):
    """Run NPT hard-square MC with log-ramped pressure. Modifies arrays in place."""
    np.random.seed(seed)
    n = x.shape[0]
    dmax = 0.2; amax = 0.2; vmax = 0.01
    acc = 0; tried = 0; vacc = 0; vtried = 0
    bestL = L
    bx = x.copy(); by = y.copy(); bt = t.copy()
    for sw in range(sweeps):
        P = P0 * (P1 / P0) ** (sw / max(1, sweeps - 1))
        for _ in range(n):
            i = np.random.randint(n)
            nx = x[i] + dmax * (2 * np.random.random() - 1)
            ny = y[i] + dmax * (2 * np.random.random() - 1)
            nt = t[i]
            if rot and np.random.random() < 0.5:
                nt = t[i] + amax * (2 * np.random.random() - 1)
            tried += 1
            if _valid_one(i, nx, ny, nt, x, y, t, L):
                x[i] = nx; y[i] = ny; t[i] = nt
                acc += 1
        # volume move (scale about the centre)
        vtried += 1
        lnL = math.log(L) + vmax * (2 * np.random.random() - 1)
        L2 = math.exp(lnL)
        f = L2 / L
        ok = True
        arg = -P * (L2 * L2 - L * L) + 2.0 * n * math.log(f)
        if arg < 0 and np.random.random() >= math.exp(arg):
            ok = False
        if ok:
            sx = x * f; sy = y * f
            if _valid_all(sx, sy, t, L2):
                x[:] = sx; y[:] = sy; L = L2; vacc += 1
                if L < bestL:
                    bestL = L; bx[:] = x; by[:] = y; bt[:] = t
        if sw % 20 == 19:
            r = acc / max(1, tried)
            if r < 0.3:
                dmax *= 0.8; amax *= 0.8
            elif r > 0.5:
                dmax = min(dmax * 1.2, 0.5); amax = min(amax * 1.2, 0.5)
            rv = vacc / max(1, vtried)
            if rv < 0.2:
                vmax *= 0.8
            elif rv > 0.5:
                vmax = min(vmax * 1.2, 0.05)
            dmax = max(dmax, 1e-7); amax = max(amax, 1e-7); vmax = max(vmax, 1e-9)
            acc = tried = vacc = vtried = 0
    x[:] = bx; y[:] = by; t[:] = bt
    return bestL


@njit(cache=True)
def squeeze(x, y, t, L, iters, seed):
    """Zero-temperature finish: tiny random moves biased toward the centre,
    then try to shrink the box (keeps only strictly valid states)."""
    np.random.seed(seed)
    n = x.shape[0]
    step = 1e-3
    for it in range(iters):
        for _ in range(n):
            i = np.random.randint(n)
            nx = x[i] + step * (2 * np.random.random() - 1) - step * 0.3 * (x[i] - L / 2) / L
            ny = y[i] + step * (2 * np.random.random() - 1) - step * 0.3 * (y[i] - L / 2) / L
            nt = t[i] + step * (2 * np.random.random() - 1)
            if _valid_one(i, nx, ny, nt, x, y, t, L):
                x[i] = nx; y[i] = ny; t[i] = nt
        f = 1.0 - step * 0.05
        sx = x * f; sy = y * f
        if _valid_all(sx, sy, t, L * f):
            x[:] = sx; y[:] = sy; L = L * f
        if it % 200 == 199:
            step *= 0.7
            if step < 1e-9:
                step = 1e-9
    return L


def random_start(n, density=0.35, seed=0):
    rng = np.random.default_rng(seed)
    L = math.sqrt(n / density)
    x = np.empty(n); y = np.empty(n); t = np.empty(n)
    k = 0
    tries = 0
    while k < n:
        tries += 1
        xi, yi, ti = rng.uniform(1, L - 1), rng.uniform(1, L - 1), rng.uniform(0, math.pi / 2)
        if _valid_one(-1, xi, yi, ti, x[:k], y[:k], t[:k], L):
            x[k] = xi; y[k] = yi; t[k] = ti; k += 1
        if tries > 200000:
            L *= 1.1; tries = 0
    return x, y, t, L


def jam(n, seed=0, sweeps=20000, P0=1.0, P1=1e7):
    x, y, t, L = random_start(n, seed=seed)
    L = npt_compress(x, y, t, L, sweeps, P0, P1, seed)
    L = squeeze(x, y, t, L, 4000, seed + 1)
    return x, y, t, L
