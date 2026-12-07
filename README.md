# polycrystal-packing

Physics-inspired packer for the Kaggle competition
[Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares):
place `n` unit squares (n = 1…1000) without overlap in the smallest
axis-aligned square. Score = Σₙ (L/√n − 1), lower is better.

| Version | Local score (exact validator) | Notes |
|---|---|---|
| grid baseline | 28.9376699165 | matches the public grid notebooks to 10 decimals |
| v0.1 polycrystal + composition | 23.0316995273 | 711 of 1000 puzzles beat the grid |
| **v0.2 + soft-to-rigid compression** | **22.9772015561** | 0 invalid, smallest gap between squares 1.9e-10 |

For reference, on 2026-12-06 the public notebooks scored about 22.0815 and the
leaderboard leader 22.0351. This is an original from-scratch baseline. It is
not a leaderboard-topping submission yet; see the roadmap below.

## The science idea: packings as polycrystals

A unit-square packing is a 2-D crystal. The square lattice is perfect only when
the container side is an integer. At a non-integer side `s = k + ε` the crystal
must break somewhere, as a polycrystalline metal does where differently
oriented grains meet.

`sqpack/polycrystal.py` grows **four axis-aligned crystallites** from the four
corners of the box and fills the diagonal **grain boundary** between them with a
**twisted grain**: `w` rows of squares rotated 45°. In diagonal coordinates
`t=(x+y)/√2`, `c=(y−x)/√2`, a structure is five numbers `(s, w, C0, T0, T1)`:

```
band (twisted grain): C0 ≤ c ≤ C0+w,  T0 ≤ t ≤ T1
TL crystal: c ≥ C0+w     BR crystal: c ≤ C0
BL crystal: t ≤ T0       TR crystal: t ≥ T1
```

Every crystal is a staircase (Young diagram). Crystals that share an edge of
the box are checked column by column or row by row. The others are separated
by a line, so non-overlap holds by construction. A numba kernel searches every
critical value of `(w, C0, T0, T1)` exactly, and a bisection on `s` (to 1e-11)
gives the smallest side that holds each `n`.

This one family **reproduces the classical records** of Göbel (1979), Stenlund
and Friedman: 5, 10, 27, 28, 40, 65, 66, 82–85 and 89 match the published
optimal or best-known sides exactly (see `tests/`).

Two composition rules are then run to a fixed point (`sqpack/build.py`):

* **drop**: s(n) ≤ s(m) for m > n, because you can delete squares.
* **epitaxial growth**: grow `q` rows and columns of lattice around a packing
  of side `L`. This gives `n + q⌊L+q⌋ + q⌊L⌋` squares in side `L+q`, which is
  how 167 puzzles inherit tilted structure from smaller ones.

### Granular jamming (`sqpack/jamming.py`)

This is an isobaric (NPT) hard-particle Monte Carlo. Squares are hard bodies:
every accepted move is checked exactly, so each state visited is a valid
packing. The box side is a dynamic variable, coupled to a pressure that is
ramped over 7 decades. The system goes from fluid to glass to a **jammed**
solid, the protocol used for hard-polygon colloids. Rotations are free, so it
can find tilt angles that lattice constructions miss. At present it beats the
constructions on only one puzzle. It is the base for the next stage (see the
roadmap).

### Soft-to-rigid compression (`sqpack/soft.py`)

The squares get a soft repulsive potential equal to the squared SAT
penetration depth, with analytic gradients (checked against finite
differences in `tests/test_soft.py`). The box is shrunk a little, the system
relaxes with L-BFGS, and the smaller box is kept only if the relaxed state is
exactly overlap-free. The step adapts (×1.5 on success, ×0.4 on failure).
Starts include the current best packing, jittered copies of it, and "vacancy"
starts: packings of n+1 to n+3 with random squares removed.

This rediscovers the best-known sides for n = 37 (6.5988) and 50 (7.5988), and
it improves 60 puzzles directly, among them n = 11, 19, 54, 69, 70, 87 and 88.
Epitaxial growth then carries those gains up to larger n (`make soft`).

## CMS-style two-level trigger validator (`sqpack/validate.py`)

This design comes from the CMS DAQ: a fast first level throws out most of the
data, and an exact second level makes the final decision.

* **L1 (float64, numba)**: re-reads each coordinate from the **15-decimal CSV
  string**, as the metric does. It finds candidate pairs with a sorted sweep and
  runs a Separating-Axis test on every pair whose circumcircles intersect.
* **HLT (exact, 60-digit mpmath)**: any pair closer than 1e-11, where float64
  can't be trusted, is re-checked from the decimal strings at 60 digits.

The writer dilates every packing by 2·10⁻¹⁰. Exact contacts then become gaps of
about 1e-10, which survive the float64 round trip (the "float64 trap" discussed
on the forum). The cost is about 6·10⁻⁹ in L per puzzle.

## Reproduce

```bash
pip install -r requirements.txt
make test          # unit tests, including classical records
make sweep         # optional: regenerate data/polycrystal_sweep.json (~5 min, 4 cores)
make soft          # optional: regenerate data/soft.json (~1.5 h, 4 cores)
make submission    # writes submission.csv (~35 MB)
make validate      # exact score
# or: docker build -t polycrystal . && docker run --rm polycrystal
```

## Roadmap toward the top of the leaderboard

1. **Contact-graph SLP polish**: linearise the active SAT contacts and shrink L
   with an LP (HiGHS) inside a trust region, finishing what the soft
   compression starts.
2. **Low-angle grain boundaries**: tilt angles other than 45° (the n=11, 17,
   18 and 68/86 records use 40.18° and arcsin((√7−1)/4)). Start jamming runs
   from polycrystal seeds instead of random fluid.
3. **Multiple twisted grains** (X-shaped and parallel bands) and staggered
   band rows (n = 86–88 still sit about 0.01 above the records).
4. Per-n residual dashboard against the community's per-puzzle leaderboard.

## Rules and licensing notes

* **Route B (from Dec 7 2026):** the submission is a best-per-puzzle merge of
  our own packings with an openly licensed public packing set, followed by our
  soft compressor on every puzzle (`scripts/routeb.py`). Rule B6a allows
  External Data that is public and free to all participants. Every public
  packing is re-validated with our checker, and the source of each puzzle is
  recorded in `sources.json` next to the submission.
* **Credits:** public packings from the Apache-2.0 notebook
  [Squares in Squares | Where the Last Gaps Hide?](https://www.kaggle.com/code/areebbb/squares-in-squares-where-the-last-gaps-hide)
  by Areeb Ali, which itself merges the community's public notebooks and
  datasets (credited there). All packings in `data/` are still generated by
  this code.
* The code is licensed **GPL-3.0** (see `LICENSE`). The competition's winner
  licence (rule B5) asks winners to license the winning submission and code
  under **CC BY 4.0 or Apache 2.0**. As sole copyright holder, the author can
  grant that extra licence to the sponsor if needed.

## Author

Brando Marzio Sabatini is a computing infrastructure engineer in the CMS Data
Acquisition group at CERN. He was previously a data-centre operator for
EUMETSAT weather-satellite missions, and he wrote *Kubernetes for Absolute
Beginners* (Apress). He brings a trigger-and-validation mindset and
reproducible infrastructure (Docker, CI, pinned environments) to optimisation
competitions. See also his Kaggle notebook *CASMI26 TRIGGER cascade
(CMS-inspired HLT rerank)*.
