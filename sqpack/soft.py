"""Soft-to-rigid compression ("granular jamming with a soft potential").

Squares interact through a soft repulsive potential equal to the squared SAT
penetration depth; walls push back the same way.  We shrink the box a little,
let the particles relax with L-BFGS (analytic gradients, numba), and keep the
smaller box only if the relaxed state is exactly overlap-free after a 1e-9
dilation.  Bisection on the shrink step gives the tightest jammed state
reachable from the starting packing.  This is the protocol used to make
jammed packings in soft-matter simulations (soft spheres compressed until the
energy can no longer vanish).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .validate import check_puzzle


@njit(cache=True)
def neighbour_pairs(x, y, cut):
    n = x.shape[0]
    order = np.argsort(x)
    out = []
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if x[j] - x[i] > cut:
                break
            dx = x[j] - x[i]; dy = y[j] - y[i]
            if dx * dx + dy * dy < cut * cut:
                out.append((i, j))
    res = np.empty((len(out), 2), np.int64)
    for k in range(len(out)):
        res[k, 0] = out[k][0]; res[k, 1] = out[k][1]
    return res


@njit(cache=True)
def energy_grad(v, pairs, L, wwall):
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
        # gradient of best**2
        a_idx = i if bi == 0 else j
        o_idx = j if bi == 0 else i
        th = t[a_idx]
        if bm == 0:
            nx = math.cos(th); ny = math.sin(th); dnx = -math.sin(th); dny = math.cos(th)
        else:
            nx = -math.sin(th); ny = math.cos(th); dnx = -math.cos(th); dny = -math.sin(th)
        # d = p_o - p_a
        ddx = x[o_idx] - x[a_idx]; ddy = y[o_idx] - y[a_idx]
        proj = ddx * nx + ddy * ny
        sg = 1.0 if proj >= 0 else -1.0
        D = t[o_idx] - th
        cD = math.cos(D); sD = math.sin(D)
        dh = 0.5 * (-(1.0 if cD >= 0 else -1.0) * sD + (1.0 if sD >= 0 else -1.0) * cD)
        E += best * best
        c2 = 2.0 * best
        # ov = 0.5 + h(D) - sg*proj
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
        for idx, p in ((i, x[i]), (n + i, y[i])):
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


def relax(x, y, t, L, iters=800):
    v = np.concatenate([x, y, t]).astype(float)
    for rnd in range(2):
        n = len(x)
        pairs = neighbour_pairs(v[:n], v[n:2 * n], 1.42 + 0.35)
        r = minimize(energy_grad, v, args=(pairs, L, 1.0), jac=True, method="L-BFGS-B",
                     options={"maxiter": iters, "ftol": 1e-30, "gtol": 1e-16, "maxcor": 30})
        v = r.x
        if r.fun < 1e-26:
            break
    n = len(x)
    return v[:n], v[n:2 * n], v[2 * n:], r.fun


def finalize(x, y, t, dil=1e-9):
    """dilate about the centroid to clear residual ~1e-12 overlaps; validate."""
    cx, cy = x.mean(), y.mean()
    X = cx + (x - cx) * (1 + dil); Y = cy + (y - cy) * (1 + dil)
    ok, L, g, _ = check_puzzle(X, Y, t, exact=False)
    return ok, L, X, Y


def compress(x, y, t, L0, steps=12, delta0=0.02, jitter=0.0, seed=0, iters=800):
    """Return (bestL, x, y, t) after repeated shrink-and-relax with adaptive step."""
    rng = np.random.default_rng(seed)
    bx, by, bt, bL = x.copy(), y.copy(), t.copy(), L0
    delta = delta0
    for _ in range(steps):
        Lt = bL - delta
        f = Lt / bL
        xs = (bx - bL / 2) * f + Lt / 2
        ys = (by - bL / 2) * f + Lt / 2
        ts = bt.copy()
        if jitter:
            ts = ts + rng.normal(0, jitter, len(ts))
            xs = xs + rng.normal(0, jitter, len(xs)); ys = ys + rng.normal(0, jitter, len(ys))
        X, Y, T, E = relax(xs, ys, ts, Lt, iters)
        ok = False
        if E < 1e-18:
            ok, LL, X2, Y2 = finalize(X, Y, T)
        if ok and LL < bL - 1e-10:
            bx, by, bt, bL = X2, Y2, T, LL
            delta *= 1.5
        else:
            delta *= 0.4
            if delta < 2e-5:
                break
    return bL, bx, by, bt


def random_jam(n, L_hi, tries=20, seed=0, iters=1500):
    """Random-start soft packing: bisection on the box side, many random
    initial 'fluids' per side; returns (L, x, y, t) of the best valid state."""
    rng = np.random.default_rng(seed)
    best = None
    lo, hi = math.sqrt(n), L_hi
    for _ in range(14):
        Lt = 0.5 * (lo + hi)
        found = None
        for _k in range(tries):
            x = rng.uniform(0.5, Lt - 0.5, n); y = rng.uniform(0.5, Lt - 0.5, n)
            t = rng.choice([0.0, math.pi / 4], n) + rng.normal(0, 0.15, n)
            X, Y, T, E = relax(x, y, t, Lt, iters)
            if E < 1e-18:
                ok, LL, X2, Y2 = finalize(X, Y, T)
                if ok:
                    found = (LL, X2, Y2, T)
                    break
        if found:
            hi = Lt
            if best is None or found[0] < best[0]:
                best = found
        else:
            lo = Lt
    return best
