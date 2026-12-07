"""Route B: best-per-puzzle merge of our packings with an openly licensed public
packing set, then our soft compressor tries to improve on every puzzle.

usage: python scripts/routeb.py PUBLIC.csv OUT_DIR [HOURS] [EXTRA_SOFT.json ...]

* PUBLIC.csv  a full submission from a public Apache-2.0 notebook (credited in
              OUT_DIR/sources.json and in the README).
* Every public puzzle is re-validated with our two-level checker (float64 SAT,
  then 60-digit mpmath on the exact CSV strings); invalid ones are ignored.
* Rows taken from the public file are written with their original strings, so
  their score is reproduced exactly; our rows are written with the usual 2e-10
  dilation.
* With HOURS > 0, deep soft-compression rounds run over all puzzles starting
  from the merged packing; improvements are validated and written as they come.
"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from sqpack.build import assemble, INFLATE
from sqpack.validate import read_submission, check_puzzle, score_submission, fmt, side_length
from sqpack.soft import compress

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def merged_rows(pub, lib, mine):
    """returns {n: (L, source, rows)} where rows are (x,y,a) strings."""
    out = {}
    for n in range(1, 1001):
        if str(n) in mine:
            sq = mine[str(n)]
            Lm = side_length(*zip(*sq)) * (1 + 2 * INFLATE)
            rows = [(fmt(x * (1 + INFLATE)), fmt(y * (1 + INFLATE)), fmt(a)) for x, y, a in sq]
        else:
            Lm = lib.L[n] * (1 + 2 * INFLATE)
            rows = [(fmt(x * (1 + INFLATE)), fmt(y * (1 + INFLATE)), fmt(a)) for x, y, a in lib.squares(n)]
        best = (Lm, "ours", rows)
        if n in pub:
            xs, ys, angs, strs, ids = pub[n]
            if len(xs) == n and sorted(ids) == list(range(n)):
                ok, Lp, _, _ = check_puzzle(xs, ys, angs, strs, exact=True)
                if ok and Lp < best[0]:
                    best = (Lp, "public", [strs[i] for i in np.argsort(ids)])
        out[n] = best
    return out


def write(out, path):
    with open(path + ".tmp", "w") as fh:
        fh.write("id,n,square_id,x,y,angle\n")
        rid = 0
        for n in range(1, 1001):
            for k, (x, y, a) in enumerate(out[n][2]):
                fh.write(f"{rid},{n},{k},{x},{y},{a}\n"); rid += 1
    os.replace(path + ".tmp", path)


def improve(args):
    n, rows, rnd = args
    x = np.array([float(r[0]) for r in rows]); y = np.array([float(r[1]) for r in rows]); t = np.array([float(r[2]) for r in rows])
    L0 = side_length(x, y, t)
    best = (L0, None)
    for k, jit in enumerate((0.0, 0.003, 0.01, 0.03)):
        L, bx, by, bt = compress(x.copy(), y.copy(), t.copy(), L0, steps=30, delta0=0.002, jitter=jit,
                                 seed=1000 * rnd + k, iters=1500)
        if L < best[0] - 1e-9:
            best = (L, list(zip(bx, by, bt)))
    if best[1] is None:
        return n, None
    xs, ys, ts = zip(*best[1])
    cx = min(xs); cy = min(ys)
    rows2 = [(fmt(a * (1 + INFLATE)), fmt(b * (1 + INFLATE)), fmt(c)) for a, b, c in best[1]]
    X = [float(r[0]) for r in rows2]; Y = [float(r[1]) for r in rows2]; T = [float(r[2]) for r in rows2]
    ok, L, _, _ = check_puzzle(X, Y, T, rows2, exact=True)
    return n, ((L, "ours+compress", rows2) if ok else None)


if __name__ == "__main__":
    pub_csv, od = sys.argv[1], sys.argv[2]
    hours = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    os.makedirs(od, exist_ok=True)
    extra = [os.path.join(R, "data", f) for f in ("jamming.json", "soft.json")]
    lib = assemble(os.path.join(R, "data", "polycrystal_sweep.json"), extra, verbose=False)
    mine = {}
    for f in sys.argv[4:]:
        for k, sq in json.load(open(f)).items():
            if k not in mine or side_length(*zip(*sq)) < side_length(*zip(*mine[k])):
                mine[k] = sq
    t0 = time.time()
    pub = read_submission(pub_csv)
    out = merged_rows(pub, lib, mine)
    sub = os.path.join(od, "submission.csv")
    write(out, sub)
    src = {n: out[n][1] for n in out}
    print("sources:", {s: sum(v == s for v in src.values()) for s in set(src.values())}, f"{time.time() - t0:.0f}s", flush=True)
    total, per = score_submission(sub, exact=True)
    print(f"merged score (validated) = {total:.10f}", flush=True)
    json.dump({"public_source": os.path.basename(pub_csv), "per_puzzle": src}, open(os.path.join(od, "sources.json"), "w"))
    rnd = 0
    while hours > 0 and time.time() - t0 < hours * 3600:
        rnd += 1
        order = sorted(range(2, 1001), key=lambda n: -(out[n][0] - math.ceil(math.sqrt(n)) + 1))
        with Pool(os.cpu_count() or 4) as pool:
            for n, res in pool.imap_unordered(improve, [(n, out[n][2], rnd) for n in order]):
                if res is not None and res[0] < out[n][0] - 1e-12:
                    print(f"round {rnd} n={n} {out[n][0]:.9f} -> {res[0]:.9f}", flush=True)
                    out[n] = res; write(out, sub)
                if time.time() - t0 > hours * 3600:
                    pool.terminate(); break
    if rnd:
        total, per = score_submission(sub, exact=True)
        print(f"final score (validated) = {total:.10f}")
