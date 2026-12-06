"""Sweep container sides and record, for every n, the smallest side at which a
polycrystal construction holds n squares (bisection to 1e-10)."""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool

import numpy as np

from .polycrystal import best_count

STEP = 0.004


def wmax_for(s):
    return int(min(14, math.floor(s)))


def f(s):
    r = best_count(s, wmax_for(s))
    return int(r[0]), (int(r[1]), float(r[2]), float(r[3]), float(r[4]))


def sweep_k(k):
    """Return {n: (s, params)} for k^2 < n < (k+1)^2 where side < k+1."""
    grid = np.arange(k + STEP, k + 1.0, STEP)
    vals = [f(s)[0] for s in grid]
    res = {}
    lo_n = k * k + 1
    hi_n = (k + 1) ** 2 - 1
    prev_s = float(k)
    prev_v = k * k
    for s, v in zip(grid, vals):
        if v > prev_v:
            for n in range(max(prev_v + 1, lo_n), min(v, hi_n) + 1):
                if n in res:
                    continue
                a, b = prev_s, float(s)
                for _ in range(40):
                    if b - a < 1e-11:
                        break
                    mid = 0.5 * (a + b)
                    if f(mid)[0] >= n:
                        b = mid
                    else:
                        a = mid
                c, params = f(b)
                res[n] = (b, params)
            prev_v = max(prev_v, v)
        prev_s = float(s)
    return res


def main(out, kmin=1, kmax=31, procs=4):
    with Pool(procs) as pool:
        parts = pool.map(sweep_k, list(range(kmax, kmin - 1, -1)), chunksize=1)
    res = {}
    for p in parts:
        res.update(p)
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in sorted(res.items())}, fh, indent=0)
    print(f"wrote {len(res)} entries to {out}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1,
         int(sys.argv[3]) if len(sys.argv) > 3 else 31)
