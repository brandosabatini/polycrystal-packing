"""Assemble the best packing for every n from all generators and write the CSV.

Sources ("detector sub-systems"):
  grid         trivial ceil(sqrt n) lattice
  polycrystal  grain + 45-degree grain-boundary constructions (sweep JSON)
  jamming      NPT hard-square Monte Carlo results (JSON with coordinates)
Composition rules ("event building"):
  drop    s(n) <= s(m) for m > n: delete squares from a bigger packing
  extend  grow an L-shaped crystal of q rows/cols around a packing of side L:
          holds n + q*floor(L+q) + q*floor(L) squares in side L+q
"""
from __future__ import annotations

import json
import math
import os
import sys

from .polycrystal import generate
from .validate import fmt, side_length

N = 1000
INFLATE = 2e-10   # relative dilation: turns exact contacts into ~1e-10 gaps


def grid_squares(n):
    k = math.ceil(math.sqrt(n))
    return [(i % k + 0.5, i // k + 0.5, 0.0) for i in range(n)]


def normalise(sq):
    """translate so the bounding box starts at (0,0); return (squares, L)."""
    xs, ys, an = zip(*sq)
    import numpy as np
    from .validate import corners
    C = corners(xs, ys, an)
    x0, y0 = C[:, :, 0].min(), C[:, :, 1].min()
    out = [(x - x0, y - y0, a) for x, y, a in sq]
    L = max(C[:, :, 0].max() - x0, C[:, :, 1].max() - y0)
    return out, float(L)


class Library:
    def __init__(self):
        self.L = {}       # n -> side
        self.recipe = {}  # n -> recipe tuple
        self.cache = {}

    def offer(self, n, L, recipe):
        if 1 <= n <= N and (n not in self.L or L < self.L[n] - 1e-13):
            self.L[n] = L
            self.recipe[n] = recipe
            return True
        return False

    def squares(self, n):
        """materialise >= n squares for recipe of n, return first n normalised."""
        if n in self.cache:
            return self.cache[n]
        r = self.recipe[n]
        kind = r[0]
        if kind == "grid":
            sq = grid_squares(n)
        elif kind == "poly":
            s, w, C0, T0, T1 = r[1]
            sq = generate(s, w, C0, T0, T1)
        elif kind == "jam":
            sq = [tuple(v) for v in r[1]]
        elif kind == "drop":
            sq = list(self.squares(r[1]))
        elif kind == "ext":
            base, q = r[1], r[2]
            sq0, L0 = normalise(self.squares(base))
            S = L0 + q
            sq = list(sq0)
            for row in range(q):          # top strip, full width
                for i in range(int(math.floor(S + 1e-12))):
                    sq.append((i + 0.5, L0 + row + 0.5, 0.0))
            for col in range(q):          # right strip below it
                for j in range(int(math.floor(L0 + 1e-12))):
                    sq.append((L0 + col + 0.5, j + 0.5, 0.0))
        else:
            raise ValueError(kind)
        if len(sq) < n:
            raise RuntimeError(f"recipe for n={n} produced {len(sq)} squares")
        sq = trim(sq, n)
        sq, _ = normalise(sq)
        self.cache[n] = sq
        return sq


def trim(sq, n):
    """keep n squares, dropping those that stick out furthest (top/right first)."""
    if len(sq) == n:
        return sq
    order = sorted(range(len(sq)), key=lambda i: max(sq[i][0], sq[i][1]))
    keep = sorted(order[:n])
    return [sq[i] for i in keep]


def assemble(poly_json=None, jam_json=None, verbose=True):
    lib = Library()
    for n in range(1, N + 1):
        lib.offer(n, float(math.ceil(math.sqrt(n))), ("grid",))
    if poly_json and os.path.exists(poly_json):
        for k, (s, params) in json.load(open(poly_json)).items():
            lib.offer(int(k), float(s), ("poly", (float(s), *params)))
    if isinstance(jam_json, str):
        jam_json = jam_json.split(",")
    for jf in (jam_json or []):
        if not os.path.exists(jf):
            continue
        for k, v in json.load(open(jf)).items():
            sq, L = normalise([tuple(p) for p in v])
            lib.offer(int(k), L * (1 + 2 * INFLATE), ("jam", sq))
    # composition fix-point
    for _ in range(6):
        changed = False
        for n in range(1, N + 1):
            L = lib.L[n]
            F = math.floor(L + 1e-12)
            for q in range(1, 32):
                m = n + q * int(math.floor(L + q + 1e-12)) + q * F
                if m <= N:
                    changed |= lib.offer(m, L + q, ("ext", n, q))
        for n in range(N - 1, 0, -1):
            if lib.L[n + 1] < lib.L[n] - 1e-13:
                lib.L[n] = lib.L[n + 1]
                lib.recipe[n] = ("drop", n + 1)
                changed = True
        if not changed:
            break
    return lib


def write_csv(lib, path):
    rid = 0
    with open(path, "w") as fh:
        fh.write("id,n,square_id,x,y,angle\n")
        for n in range(1, N + 1):
            sq = lib.squares(n)
            for k, (x, y, a) in enumerate(sq):
                X = (x + 0.0) * (1 + INFLATE)
                Y = (y + 0.0) * (1 + INFLATE)
                fh.write(f"{rid},{n},{k},{fmt(X)},{fmt(Y)},{fmt(a)}\n")
                rid += 1


def predicted_score(lib):
    return sum(lib.L[n] / math.sqrt(n) - 1 for n in range(1, N + 1))


if __name__ == "__main__":
    lib = assemble(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"predicted score {predicted_score(lib):.6f}")
    write_csv(lib, sys.argv[3] if len(sys.argv) > 3 else "submission.csv")
