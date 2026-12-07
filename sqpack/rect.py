"""Squeezable rectangular blocks (soft compression in an a x b box).

A block of m unit squares in an integer a x b rectangle is *squeezable* if it
still fits in (a - d) x (b - d) for some d > 0.  Pinwheel composition of two
squeezable blocks A, B with two perfect grid blocks C, D gives a packing of
N^2 - wA - wB squares in a square of side N - min(dA, dB) (waste in the
blocks only; the grid blocks are rigid).  Blocks are found here by soft
compression in a rectangle and reused for every N: a 'defect library'.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .soft import neighbour_pairs
from .validate import corners, _l1_pairs


@njit(cache=True)
def energy_grad_rect(v, pairs, Lx, Ly, wwall):
    n = v.shape[0] // 3
    x = v[:n]; y = v[n:2 * n]; t = v[2 * n:]
    g = np.zeros_like(v)
    E = 0.0
    for k in range(pairs.shape[0]):
        i = pairs[k, 0]; j = pairs[k, 1]
        dx = x[j] - x[i]; dy = y[j] - y[i]
        if dx * dx + dy * dy >= 2.0:
            continue
        best = 1e300; bi = -1; bm = 0
        for q in range(2):
            a_idx = i if q == 0 else j
            o_idx = j if q == 0 else i
            th = t[a_idx]
            for m in range(2):
                if m == 0:
                    nx = math.cos(th); ny = math.sin(th)
                else:
                    nx = -math.sin(th); ny = math.cos(th)
                D = t[o_idx] - th
                ho = 0.5 * (abs(math.cos(D)) + abs(math.sin(D)))
                ov = 0.5 + ho - abs(dx * nx + dy * ny)
                if ov < best:
                    best = ov; bi = q; bm = m
        if best <= 0.0:
            continue
        a_idx = i if bi == 0 else j
        o_idx = j if bi == 0 else i
        th = t[a_idx]
        if bm == 0:
            nx = math.cos(th); ny = math.sin(th); dnx = -math.sin(th); dny = math.cos(th)
        else:
            nx = -math.sin(th); ny = math.cos(th); dnx = -math.cos(th); dny = -math.sin(th)
        ddx = x[o_idx] - x[a_idx]; ddy = y[o_idx] - y[a_idx]
        proj = ddx * nx + ddy * ny
        sg = 1.0 if proj >= 0 else -1.0
        D = t[o_idx] - th
        cD = math.cos(D); sD = math.sin(D)
        dh = 0.5 * (-(1.0 if cD >= 0 else -1.0) * sD + (1.0 if sD >= 0 else -1.0) * cD)
        E += best * best
        c2 = 2.0 * best
        g[o_idx] += c2 * (-sg * nx)
        g[n + o_idx] += c2 * (-sg * ny)
        g[a_idx] += c2 * (sg * nx)
        g[n + a_idx] += c2 * (sg * ny)
        g[2 * n + o_idx] += c2 * dh
        g[2 * n + a_idx] += c2 * (-dh - sg * (ddx * dnx + ddy * dny))
    for i in range(n):
        c = math.cos(t[i]); s = math.sin(t[i])
        e = 0.5 * (abs(c) + abs(s))
        de = 0.5 * (-(1.0 if c >= 0 else -1.0) * s + (1.0 if s >= 0 else -1.0) * c)
        for idx, p, L in ((i, x[i], Lx), (n + i, y[i], Ly)):
            lo = e - p
            if lo > 0:
                E += wwall * lo * lo
                g[idx] += -2 * wwall * lo
                g[2 * n + i] += 2 * wwall * lo * de
            hi = p + e - L
            if hi > 0:
                E += wwall * hi * hi
                g[idx] += 2 * wwall * hi
                g[2 * n + i] += 2 * wwall * hi * de
    return E, g


def relax_rect(x, y, t, Lx, Ly, iters=1500):
    v = np.concatenate([x, y, t]).astype(float)
    n = len(x)
    r = None
    for _ in range(3):
        pairs = neighbour_pairs(v[:n], v[n:2 * n], 1.77)
        r = minimize(energy_grad_rect, v, args=(pairs, Lx, Ly, 1.0), jac=True, method="L-BFGS-B",
                     options={"maxiter": iters, "ftol": 1e-30, "gtol": 1e-16, "maxcor": 30})
        v = r.x
        if r.fun < 1e-26:
            break
    return v[:n], v[n:2 * n], v[2 * n:], r.fun


def fits_rect(x, y, t, Lx, Ly, dil=1e-9):
    """dilate about the box centre; True if overlap-free and inside Lx x Ly."""
    cx, cy = Lx / 2, Ly / 2
    X = cx + (x - cx) * (1 + dil); Y = cy + (y - cy) * (1 + dil)
    C = corners(X, Y, t)
    if C[:, :, 0].min() < -1e-12 or C[:, :, 1].min() < -1e-12:
        return False, None
    w = C[:, :, 0].max() - C[:, :, 0].min(); h = C[:, :, 1].max() - C[:, :, 1].min()
    mg, _ = _l1_pairs(X, Y, t, 1e-11)
    if mg < 0:
        return False, None
    return True, (w, h, X - C[:, :, 0].min(), Y - C[:, :, 1].min())


def squeeze_rect(x, y, t, a, b, d0=0.0, delta0=0.01, iters=1500, maxsteps=40):
    """largest d with the packing (relaxed) fitting in (a-d) x (b-d)."""
    bx, by, bt, bd = x.copy(), y.copy(), t.copy(), d0
    step = delta0
    for _ in range(maxsteps):
        d = bd + step
        Lx, Ly = a - d, b - d
        fx = Lx / (a - bd); fy = Ly / (b - bd)
        X, Y, T, E = relax_rect(bx * fx, by * fy, bt, Lx, Ly, iters)
        ok = False
        if E < 1e-20:
            ok, info = fits_rect(X, Y, T, Lx, Ly)
        if ok and max(info[0] - Lx, info[1] - Ly) <= 1e-12:
            w, h = info[0], info[1]
            bd = min(a - w, b - h); bx, by, bt = info[2], info[3], T
            step *= 1.5
        else:
            step *= 0.4
            if step < 1e-6:
                break
    return bd, bx, by, bt
