"""Long-running worker for one Kaggle CPU notebook ("fan-out" shard).

usage: python scripts/fanout.py SHARD NSHARDS HOURS OUT.json
Repeats deep soft-compression rounds (new random seeds each round) over the
puzzles n with n % NSHARDS == SHARD, largest expected gain first, until the
time budget is used.  Improvements are written to OUT.json after every puzzle,
so a notebook that is stopped early still keeps its results.
"""
import json, math, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_soft  # noqa: E402  (same directory)

if __name__ == "__main__":
    shard, nsh, hours, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    R = run_soft.ROOT
    base = os.path.join(R, "data", "soft.json")
    res = json.load(open(out)) if os.path.exists(out) else json.load(open(base))
    json.dump(res, open(out, "w"))
    ns = [n for n in range(2, 1001) if n % nsh == shard and not (math.isqrt(n) ** 2 == n or math.isqrt(n + 2) ** 2 - n in (1, 2))]
    t0 = time.time(); rnd = 0
    while time.time() - t0 < hours * 3600:
        rnd += 1
        jobs = [(n, "deep", rnd) for n in ns]
        with Pool(os.cpu_count() or 4, initializer=run_soft.init, initargs=([out],)) as pool:
            for n, L0, L, sq in pool.imap_unordered(run_soft.job, jobs):
                if sq is not None:
                    res[str(n)] = sq
                    json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
                    print(f"round {rnd} n={n} {L0:.6f} -> {L:.6f}", flush=True)
                if time.time() - t0 > hours * 3600:
                    pool.terminate(); break
    print("done", rnd, "rounds")
