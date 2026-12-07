"""Soft-to-rigid compression campaign over many n, results merged into a JSON.

usage: python scripts/run_soft.py OUT.json NMIN NMAX [MODE]
MODE 'full' (several starts, holes) or 'quick' (one jittered start).
Env: PROCS (default 4), BUDGET seconds (default 3600).
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqpack.build import assemble
from sqpack.soft import compress
from sqpack.validate import side_length

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = None


def init(extra):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global LIB
    LIB = assemble(os.path.join(ROOT, "data/polycrystal_sweep.json"),
                   [os.path.join(ROOT, "data/jamming.json")] + extra)


def arr(sq):
    return (np.array([s[0] for s in sq]), np.array([s[1] for s in sq]), np.array([s[2] for s in sq]))


def job(args):
    n, mode = args[0], args[1]
    rnd = args[2] if len(args) > 2 else 0
    rng = np.random.default_rng(n * 1000 + rnd)
    starts = []
    x, y, t = arr(LIB.squares(n))
    L0 = LIB.L[n]
    starts.append((x, y, t, 0.0))
    starts.append((x, y, t, 0.02))
    if mode in ("full", "deep"):
        starts.append((x, y, t, 0.05))
        hs = (1, 2, 3) if mode == "full" else tuple(int(v) for v in rng.choice(np.arange(1, 9), 4, replace=False))
        for h in hs:
            if n + h <= 1000:
                X, Y, T = arr(LIB.squares(n + h))
                keep = np.sort(rng.choice(n + h, n, replace=False))
                starts.append((X[keep], Y[keep], T[keep], 0.02))
    best = (L0, None)
    for k, (X, Y, T, jit) in enumerate(starts):
        Ls = side_length(X, Y, T)
        f = 1 + 1e-9
        L, bx, by, bt = compress(X * f, Y * f, T, Ls * f + 1e-9, steps=12 if mode == "quick" else 25,
                                 jitter=jit, seed=k + 100 * rnd)
        if L < best[0] - 1e-9:
            best = (L, [(float(a), float(b), float(c)) for a, b, c in zip(bx, by, bt)])
    return n, L0, best[0], best[1]


if __name__ == "__main__":
    out, nmin, nmax = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "full"
    budget = float(os.environ.get("BUDGET", "3600"))
    res = json.load(open(out)) if os.path.exists(out) else {}
    t0 = time.time()
    def trivial(n):  # perfect squares and k^2-1, k^2-2 are proven optimal on the grid
        k = math.isqrt(n)
        k1 = math.isqrt(n + 2)
        return k * k == n or (k1 * k1 - n) in (1, 2)
    jobs = [(n, mode) for n in range(nmin, nmax + 1) if not trivial(n)]
    with Pool(int(os.environ.get("PROCS", "4")), initializer=init, initargs=([out] if os.path.exists(out) else [],)) as pool:
        for n, L0, L, sq in pool.imap_unordered(job, jobs):
            if sq is not None:
                res[str(n)] = sq
                tmp = out + ".tmp"
                json.dump(res, open(tmp, "w")); os.replace(tmp, out)
            print(f"n={n} {L0:.6f} -> {L:.6f} gain/sqrt(n)={(L0 - L) / math.sqrt(n):.5f} t={time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > budget:
                print("budget reached", flush=True)
                pool.terminate()
                break
