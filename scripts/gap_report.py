"""Compare our per-n sides with the public per-puzzle best (targets only;
these numbers come from the public Apache-2.0 'Per-Puzzle Leaderboard'
notebook, no packings are used)."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqpack.build import assemble
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = assemble(os.path.join(R, "data/polycrystal_sweep.json"), [os.path.join(R, "data/jamming.json"), os.path.join(R, "data/soft.json")])
rec = {int(k): v for k, v in json.load(open(os.path.join(R, "data/public_per_puzzle_best_2026-12-07.json"))).items()}
rows = sorted((((lib.L[n] - L) / math.sqrt(n)), n, L, lib.L[n]) for n, L in rec.items())[::-1]
print(f"deficit on {len(rec)} listed puzzles: {sum(r[0] for r in rows):.4f}")
for d, n, L, ours in rows[:30]:
    print(f"n={n:4d} best={L:.6f} ours={ours:.6f} loss={d:.5f}")
