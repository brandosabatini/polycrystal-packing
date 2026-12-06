"""Polycrystal constructions: two axis-aligned 'grains' plus a 45-degree
'grain boundary' band.

Physics picture
---------------
A dense packing of unit squares is a 2-D crystal.  The square lattice is
perfect only when the container side is an integer.  For every other side the
lattice has to be broken somewhere, exactly like a polycrystalline metal in
which differently oriented grains meet along grain boundaries.  We grow four
axis-aligned crystallites from the four corners of the container (TL, BR, BL,
TR) and let a twisted grain (squares rotated by 45 degrees, w rows thick)
fill the diagonal boundary between them.  The rotated grain is the 'twin
boundary' that lets the crystal relax its misfit with the container walls.
Göbel's 1979 constructions (side a+1+b/sqrt2) are special cases.

Coordinates: t = (x+y)/sqrt2 runs along the diagonal, c = (y-x)/sqrt2 across it.
Parameters (s, w, C0, T0, T1):
    band of w rows occupies C0 <= c <= C0+w, restricted to T0 <= t <= T1
    TL crystal: c >= C0+w      BR crystal: c <= C0
    BL crystal: t <= T0        TR crystal: t >= T1
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

R2 = math.sqrt(2.0)
EPS = 1e-11


@njit(cache=True)
def _floor(v):
    return math.floor(v + 1e-11)


@njit(cache=True)
def _stairs(K, F):
    """column heights of a staircase {i+j<=K, i,j<F}; K may be negative."""
    h = np.zeros(F, np.int64)
    for i in range(F):
        v = K - i + 1
        if v < 0:
            v = 0
        if v > F:
            v = F
        h[i] = v
    return h


@njit(cache=True)
def count(s, w, C0, T0, T1):
    F = int(math.floor(s + 1e-11))
    C1 = C0 + w
    # TL & BR staircases (column heights, anchored left / right respectively)
    hTL = _stairs(_floor(s - 2.0 - R2 * C1), F)   # TL column i (from left), height from top
    hBR = _stairs(_floor(s - 2.0 + R2 * C0), F)   # BR column i (from right), height from bottom
    # TL row widths (row j from top) == column heights by symmetry of staircase
    wTL = hTL
    wBR = hBR  # BR row j (from bottom) width from right
    total = 0
    for i in range(F):
        total += hTL[i] + hBR[i]
    # band rows
    rs2 = R2 * s
    for r in range(w):
        clo = C0 + r
        chi = clo + 1.0
        a = max(abs(clo), abs(chi))
        lo = max(a, T0)
        hi = min(rs2 - a, T1)
        if hi - lo >= -1e-11:
            total += _floor(hi - lo)
    # BL staircase: cell (i,j) [i,i+1]x[j,j+1] with i+j <= sqrt2*T0-2,
    # must avoid TL column i (y in [s-hTL[i], s]) and BR row j (x in [s-wBR[j], s])
    KBL = _floor(R2 * T0 - 2.0)
    if KBL >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KBL:
                    break
                if j + 1.0 > s - hTL[i] + 1e-11:
                    break
                if i + 1.0 > s - wBR[j] + 1e-11:
                    continue
                total += 1
    # TR staircase: cell [s-i-1,s-i]x[s-j-1,s-j], i+j <= 2s-2-sqrt2*T1
    # avoid BR column i (from right, y in [0,hBR[i]]) and TL row j (from top, x in [0,wTL[j]])
    KTR = _floor(2.0 * s - 2.0 - R2 * T1)
    if KTR >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KTR:
                    break
                if s - j - 1.0 < hBR[i] - 1e-11:
                    break
                if s - i - 1.0 < wTL[j] - 1e-11:
                    continue
                total += 1
    return total


def generate(s, w, C0, T0, T1):
    """Return list of (x, y, angle) for the configuration."""
    out = []
    F = int(math.floor(s + 1e-11))
    C1 = C0 + w
    KTL = math.floor(s - 2.0 - R2 * C1 + 1e-11)
    KBR = math.floor(s - 2.0 + R2 * C0 + 1e-11)
    hTL = [max(0, min(F, KTL - i + 1)) for i in range(F)]
    hBR = [max(0, min(F, KBR - i + 1)) for i in range(F)]
    for i in range(F):
        for j in range(hTL[i]):  # TL: cell [i,i+1] x [s-j-1, s-j]
            out.append((i + 0.5, s - j - 0.5, 0.0))
        for j in range(hBR[i]):  # BR: cell [s-i-1, s-i] x [j, j+1]
            out.append((s - i - 0.5, j + 0.5, 0.0))
    rs2 = R2 * s
    for r in range(w):
        clo = C0 + r
        chi = clo + 1.0
        a = max(abs(clo), abs(chi))
        lo = max(a, T0)
        hi = min(rs2 - a, T1)
        if hi - lo < -1e-11:
            continue
        m = math.floor(hi - lo + 1e-11)
        cc = clo + 0.5
        for k in range(m):
            t = lo + 0.5 + k
            out.append(((t - cc) / R2, (t + cc) / R2, math.pi / 4))
    KBL = math.floor(R2 * T0 - 2.0 + 1e-11)
    if KBL >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KBL or j + 1.0 > s - hTL[i] + 1e-11:
                    break
                if i + 1.0 > s - hBR[j] + 1e-11:
                    continue
                out.append((i + 0.5, j + 0.5, 0.0))
    KTR = math.floor(2.0 * s - 2.0 - R2 * T1 + 1e-11)
    if KTR >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KTR or s - j - 1.0 < hBR[i] - 1e-11:
                    break
                if s - i - 1.0 < hTL[j] - 1e-11:
                    continue
                out.append((s - i - 0.5, s - j - 0.5, 0.0))
    return out


@njit(cache=True)
def _bl(s, F, hTL, hBR, T0):
    KBL = _floor(R2 * T0 - 2.0)
    tot = 0
    if KBL >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KBL or j + 1.0 > s - hTL[i] + 1e-11:
                    break
                if i + 1.0 > s - hBR[j] + 1e-11:
                    continue
                tot += 1
    return tot


@njit(cache=True)
def _tr(s, F, hTL, hBR, T1):
    KTR = _floor(2.0 * s - 2.0 - R2 * T1)
    tot = 0
    if KTR >= 0:
        for i in range(F):
            for j in range(F):
                if i + j > KTR or s - j - 1.0 < hBR[i] - 1e-11:
                    break
                if s - i - 1.0 < hTL[j] - 1e-11:
                    continue
                tot += 1
    return tot


@njit(cache=True)
def best_count(s, wmax):
    """Search the structural parameters at fixed side s.

    Returns (count, w, C0, T0, T1).  Decomposes the count into
    TL + BR + BL(T0) + TR(T1) + sum_rows(T0, T1) and searches all (T0, T1)
    candidate pairs exactly for each band offset C0.
    """
    INF = 1e9
    F = int(math.floor(s + 1e-11))
    rs2 = R2 * s
    bc = -1
    bw = 0; bC0 = 0.0; bT0 = -INF; bT1 = INF
    nT = F + 2
    T0c = np.empty(nT); T1c = np.empty(nT)
    T0c[0] = -INF; T1c[0] = INF
    for k in range(F + 1):
        T0c[k + 1] = (k + 2.0) / R2
        T1c[k + 1] = (2.0 * s - 2.0 - k) / R2
    BL = np.zeros(nT, np.int64); TR = np.zeros(nT, np.int64)
    for w in range(0, wmax + 1):
        cands = []
        for k in range(-2, 2 * F + 3):
            cands.append((s - 2.0 - k) / R2 - w)
            cands.append((k - s + 2.0) / R2)
        for m in range(1, 2 * F + 3):
            a = (rs2 - m) / 2.0
            for r in (0, 1, w - 1, w):
                if r < 0 or r > w:
                    continue
                cands.append(a - r)
                cands.append(-a - r)
        lo = np.empty(max(w, 1)); hi = np.empty(max(w, 1))
        for C0 in cands:
            if C0 + w < -rs2 / 2 or C0 > rs2 / 2:
                continue
            C1 = C0 + w
            hTL = _stairs(_floor(s - 2.0 - R2 * C1), F)
            hBR = _stairs(_floor(s - 2.0 + R2 * C0), F)
            base = 0
            for i in range(F):
                base += hTL[i] + hBR[i]
            for r in range(w):
                clo = C0 + r
                a = max(abs(clo), abs(clo + 1.0))
                lo[r] = a; hi[r] = rs2 - a
            for q in range(nT):
                BL[q] = _bl(s, F, hTL, hBR, T0c[q])
                TR[q] = _tr(s, F, hTL, hBR, T1c[q])
            for p in range(nT):
                T0 = T0c[p]
                for q in range(nT):
                    T1 = T1c[q]
                    if T1 < T0:
                        continue
                    tot = base + BL[p] + TR[q]
                    for r in range(w):
                        L0 = max(lo[r], T0); H0 = min(hi[r], T1)
                        if H0 - L0 >= -1e-11:
                            tot += _floor(H0 - L0)
                    if tot > bc:
                        bc = tot; bw = w; bC0 = C0; bT0 = T0; bT1 = T1
    return bc, bw, bC0, bT0, bT1
