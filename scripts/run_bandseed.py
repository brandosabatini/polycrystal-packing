"""Band seeds for the puzzles stuck at a whole-number side k.

A packing at side exactly k is usually the rigid k x k grid minus vacancies:
every row and column is a solid line of squares, so compression cannot move
it.  A wide low-angle twisted band (polytheta, theta ~ 5-12 deg, w ~ k-3 rows)
holds about k^2 - k - 2 squares at side k - 1e-7 and breaks every row and
column, so the soft compressor can squeeze it below k.  For each stuck n we
trim the band packing to n squares (removing axis squares far from the band)
and run a few jittered compression rounds.

usage: python scripts/run_bandseed.py OUT.json [KMIN KMAX]   env PROCS, ROUNDS
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from sqpack.build import assemble
from sqpack.experimental.polytheta import search_theta_tight, generate_theta
from sqpack.soft import compress
from sqpack.validate import check_puzzle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THS = np.radians(np.linspace(3, 20, 69))


def band(k):
    s = k - 1e-7
    r = search_theta_tight(s, THS, k)
    return s, np.array(generate_theta(s, r[1], r[2], r[3], r[4], r[5]))


def job(args):
    n, s, sq, rounds = args
    rng = np.random.default_rng(n)
    best = (s, None)
    for trial in range(2):
        q = sq.copy()
        if len(q) > n:
            ax = np.where(np.abs(q[:, 2]) < 1e-12)[0]
            if trial == 0:  # far corners first
                d = np.hypot(q[ax, 0] - s / 2, q[ax, 1] - s / 2)
                rm = ax[np.argsort(-d)[:len(q) - n]]
            else:
                rm = rng.choice(ax, len(q) - n, replace=False)
            q = np.delete(q, rm, axis=0)
        x, y, t, L = q[:, 0].copy(), q[:, 1].copy(), q[:, 2].copy(), s
        for r in range(rounds):
            jit = float(rng.choice([1e-3, 3e-3, 1e-2]))
            L2, x2, y2, t2 = compress(x, y, t, L, steps=40, delta0=0.003, jitter=jit,
                                      seed=n * 100 + r + 50 * trial, iters=2000)
            if L2 < L:
                L, x, y, t = L2, x2, y2, t2
        if L < best[0] and check_puzzle(x, y, t, exact=False)[0]:
            best = (L, [(float(a), float(b), float(c)) for a, b, c in zip(x, y, t)])
    return n, best[0], best[1]


if __name__ == "__main__":
    out = sys.argv[1]
    kmin, kmax = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (10, 32)
    rounds = int(os.environ.get("ROUNDS", "3"))
    lib = assemble(os.path.join(ROOT, "data/polycrystal_sweep.json"),
                   [os.path.join(ROOT, f) for f in ("data/jamming.json", "data/soft.json")], verbose=False)
    res = json.load(open(out)) if os.path.exists(out) else {}
    jobs = []
    for k in range(kmin, kmax + 1):
        stuck = [n for n in range((k - 1) ** 2 + 1, min(k * k - 2, 1000) + 1)
                 if abs(lib.L[n] - k) < 1e-8 and str(n) not in res]
        if not stuck:
            continue
        s, sq = band(k)
        for n in stuck:
            if len(sq) >= n:
                jobs.append((n, s, sq, rounds))
        print(f"k={k}: band holds {len(sq)}, stuck {len(stuck)}, seeded {sum(len(sq) >= n for n in stuck)}", flush=True)
    t0 = time.time(); gain = 0.0
    with Pool(int(os.environ.get("PROCS", "4"))) as p:
        for n, L, sq in p.imap_unordered(job, jobs):
            if sq is not None and L < lib.L[n] - 1e-9:
                res[str(n)] = sq
                gain += (lib.L[n] - L) / math.sqrt(n)
                json.dump(res, open(out, "w"))
            print(f"n={n} L={L:.6f} total_gain={gain:.5f} t={time.time() - t0:.0f}s", flush=True)
