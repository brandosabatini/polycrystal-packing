"""Run the NPT jamming optimiser on a list of n and keep improvements.

usage: python scripts/run_jamming.py OUT.json SWEEPS SEEDS n1 n2 ...
"""
import json, math, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqpack.jamming import jam
from sqpack.validate import check_puzzle


def task(args):
    n, seed, sweeps = args
    x, y, t, L = jam(n, seed=seed, sweeps=sweeps)
    ok, LL, g, _ = check_puzzle(x, y, t, exact=False)
    return n, (LL if ok else math.inf), [(float(a), float(b), float(c)) for a, b, c in zip(x, y, t)]


if __name__ == "__main__":
    out, sweeps, seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ns = [int(a) for a in sys.argv[4:]]
    best = json.load(open(out)) if os.path.exists(out) else {}
    jobs = [(n, s, sweeps) for n in ns for s in range(seeds)]
    with Pool(int(os.environ.get("PROCS", "3"))) as pool:
        for n, L, sq in pool.imap_unordered(task, jobs):
            k = str(n)
            cur = best.get(k)
            from sqpack.validate import side_length
            curL = side_length(*zip(*cur)) if cur else math.inf
            if L < curL:
                best[k] = sq
                json.dump(best, open(out, "w"))
                print(f"n={n} improved -> {L:.6f}", flush=True)
