"""Polycrystal with a grain boundary at an arbitrary angle theta.

Generalises polycrystal.py: the twisted grain is a band of w rows whose squares
are rotated by theta (not only 45 degrees).  Near-45-degree bands
(theta ~ 40-41 degrees) let the rows of the band slide against the
staircase steps of the axis crystals, a low-energy 'vicinal' grain boundary.
Coordinates: d = (cos th, sin th) along the band, m = (-sin th, cos th) across.
Band rows occupy C0 + r <= p.m <= C0 + r + 1; TL crystal p.m >= C0 + w;
BR crystal p.m <= C0; BL crystal p.d <= T0; TR crystal p.d >= T1.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

E = 1e-11


@njit(cache=True)
def _row_range(s, th, clo, chi):
    c = math.cos(th); sn = math.sin(th)
    lo = -1e18; hi = 1e18
    for cc in (clo, chi):
        lo = max(lo, cc * sn / c, -cc * c / sn)
        hi = min(hi, (s + cc * sn) / c, (s - cc * c) / sn)
    return lo, hi


@njit(cache=True)
def _cols(s, th, C0, C1, F):
    """TL column heights (from top) and BR column heights (from bottom, columns from right)."""
    c = math.cos(th); sn = math.sin(th)
    hTL = np.zeros(F, np.int64); hBR = np.zeros(F, np.int64)
    for i in range(F):
        # TL cell [i,i+1]x[s-j-1,s-j]: min m at corner (i+1, s-j-1): -sn(i+1)+c(s-j-1) >= C1
        v = s - 1.0 - (C1 + sn * (i + 1)) / c
        h = int(math.floor(v + E)) + 1 if v >= -E else 0
        hTL[i] = min(max(h, 0), F)
        # BR cell [s-i-1,s-i]x[j,j+1]: max m at corner (s-i-1, j+1): -sn(s-i-1)+c(j+1) <= C0
        v2 = (C0 + sn * (s - i - 1)) / c - 1.0
        h2 = int(math.floor(v2 + E)) + 1 if v2 >= -E else 0
        hBR[i] = min(max(h2, 0), F)
    return hTL, hBR


@njit(cache=True)
def count_theta(s, th, w, C0, T0, T1):
    F = int(math.floor(s + E))
    C1 = C0 + w
    hTL, hBR = _cols(s, th, C0, C1, F)
    # consistency: a TL column must not overlap the BR column at the same x
    # (TL column i is at x=i; BR column i is at x=s-i-1): checked as rectangles
    tot = 0
    for i in range(F):
        tot += hTL[i] + hBR[i]
    for i in range(F):
        for i2 in range(F):
            # TL col i: x in [i,i+1], y in [s-hTL, s]; BR col i2: x in [s-i2-1, s-i2], y in [0,hBR]
            if hTL[i] > 0 and hBR[i2] > 0:
                if i + 1 > s - i2 - 1 + E and s - i2 > i + E:
                    if s - hTL[i] < hBR[i2] - E:
                        return -1
    c = math.cos(th); sn = math.sin(th)
    for r in range(w):
        lo, hi = _row_range(s, th, C0 + r, C0 + r + 1.0)
        lo = max(lo, T0); hi = min(hi, T1)
        if hi - lo >= -E:
            tot += int(math.floor(hi - lo + E))
    # BL crystal: cell (i,j) with max d corner (i+1,j+1): c(i+1)+sn(j+1) <= T0
    if T0 > -1e8:
        for i in range(F):
            for j in range(F):
                if c * (i + 1) + sn * (j + 1) > T0 + E:
                    break
                if j + 1.0 > s - hTL[i] + E:
                    break
                # BR row j: BR col widths -> BR occupies x >= s - (#cols with hBR > j)
                wbr = 0
                for q in range(F):
                    if hBR[q] > j:
                        wbr = q + 1
                if i + 1.0 > s - wbr + E:
                    continue
                tot += 1
    if T1 < 1e8:
        for i in range(F):
            for j in range(F):
                # TR cell [s-i-1,s-i]x[s-j-1,s-j]; min d corner (s-i-1,s-j-1)
                if c * (s - i - 1) + sn * (s - j - 1) < T1 - E:
                    break
                if s - j - 1.0 < hBR[i] - E:
                    break
                wtl = 0
                for q in range(F):
                    if hTL[q] > j:
                        wtl = q + 1
                if s - i - 1.0 < wtl - E:
                    continue
                tot += 1
    return tot


def generate_theta(s, th, w, C0, T0, T1):
    F = int(math.floor(s + E)); C1 = C0 + w
    hTL, hBR = _cols(s, th, C0, C1, F)
    out = []
    for i in range(F):
        for j in range(hTL[i]):
            out.append((i + 0.5, s - j - 0.5, 0.0))
        for j in range(hBR[i]):
            out.append((s - i - 0.5, j + 0.5, 0.0))
    c = math.cos(th); sn = math.sin(th)
    for r in range(w):
        lo, hi = _row_range(s, th, C0 + r, C0 + r + 1.0)
        lo = max(lo, T0); hi = min(hi, T1)
        if hi - lo < -E:
            continue
        m = int(math.floor(hi - lo + E)); cc = C0 + r + 0.5
        for k in range(m):
            t = lo + 0.5 + k
            out.append((t * c - cc * sn, t * sn + cc * c, th))
    if T0 > -1e8:
        for i in range(F):
            for j in range(F):
                if c * (i + 1) + sn * (j + 1) > T0 + E or j + 1.0 > s - hTL[i] + E:
                    break
                wbr = max([q + 1 for q in range(F) if hBR[q] > j], default=0)
                if i + 1.0 > s - wbr + E:
                    continue
                out.append((i + 0.5, j + 0.5, 0.0))
    if T1 < 1e8:
        for i in range(F):
            for j in range(F):
                if c * (s - i - 1) + sn * (s - j - 1) < T1 - E or s - j - 1.0 < hBR[i] - E:
                    break
                wtl = max([q + 1 for q in range(F) if hTL[q] > j], default=0)
                if s - i - 1.0 < wtl - E:
                    continue
                out.append((s - i - 0.5, s - j - 0.5, 0.0))
    return out


@njit(cache=True)
def search_theta(s, thetas, wmax, nC0, nT):
    """grid search; returns best (count, th, w, C0, T0, T1)."""
    best = -1; bth = 0.0; bw = 0; bC0 = 0.0; bT0 = -1e9; bT1 = 1e9
    F = int(math.floor(s + E))
    for th in thetas:
        c = math.cos(th); sn = math.sin(th)
        span = s * (c + sn)
        for w in range(1, wmax + 1):
            for a in range(nC0):
                C0 = -s * c + (s * (c + sn)) * a / (nC0 - 1) - w / 2.0
                # T options: none, or symmetric grid
                for p in range(nT + 1):
                    T0 = -1e9 if p == 0 else span * 0.5 * p / (nT + 1)
                    for q in range(nT + 1):
                        T1 = 1e9 if q == 0 else span - span * 0.5 * q / (nT + 1)
                        cnt = count_theta(s, th, w, C0, T0, T1)
                        if cnt > best:
                            best = cnt; bth = th; bw = w; bC0 = C0; bT0 = T0; bT1 = T1
    return best, bth, bw, bC0, bT0, bT1


@njit(cache=True)
def search_theta_tight(s, thetas, wmax):
    """C0 candidates where a TL or BR staircase corner touches the band edge."""
    best = -1; bth = 0.0; bw = 0; bC0 = 0.0
    F = int(math.floor(s + E))
    for th in thetas:
        c = math.cos(th); sn = math.sin(th)
        for w in range(1, wmax + 1):
            for i in range(-1, F + 1):
                for j in range(-1, F + 1):
                    for kind in range(2):
                        if kind == 0:
                            C0 = -sn * (i + 1) + c * (s - j - 1) - w
                        else:
                            C0 = -sn * (s - i - 1) + c * (j + 1)
                        cnt = count_theta(s, th, w, C0, -1e9, 1e9)
                        if cnt > best:
                            best = cnt; bth = th; bw = w; bC0 = C0
    return best, bth, bw, bC0, -1e9, 1e9
