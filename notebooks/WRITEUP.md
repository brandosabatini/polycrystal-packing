# Squares in Squares: Polycrystals, Jamming and a CMS-style Trigger Validator

*Brando Marzio Sabatini, computing infrastructure engineer, CMS DAQ at CERN*

This notebook builds every packing from scratch and does not merge anyone
else's packings. It runs end to end in about 6 minutes on Kaggle CPUs. The slow
compression results are embedded as data.
**Local exact score: 22.9772** (grid baseline: 28.9377).

## Why "polycrystal"?

In my day job I keep CMS online data-acquisition computers running. That
detector works because of layered physics: crystals, lattices and the defects
between them. A packing of unit squares is a 2-D crystal. When the box side is
not an integer, the square lattice has to break somewhere. Nature solves the
same misfit problem with **grain boundaries**: crystallites with different
orientations meet along a defect line.

This solver grows **four axis-aligned crystallites** from the corners of the
box and fills the diagonal boundary between them with a **twisted grain** of
45°-rotated squares, `w` rows thick. A whole structure is five numbers. A numba
kernel searches all critical values exactly, and a bisection gives the smallest
side for every `n`. This single family reproduces Göbel's 1979 constructions and
the records of Stenlund and Friedman: n = 5, 10, 27, 28, 40, 65, 66, 82–85 and 89
match exactly.

Two composition rules then spread the structure across all 1000 puzzles:

* **drop**: delete squares from a larger packing.
* **epitaxial growth**: grow q lattice rows and columns around a packing of
  side L. This gives n + q⌊L+q⌋ + q⌊L⌋ squares in side L+q.

## Granular jamming

Squares are treated as hard particles in an **isobaric Monte Carlo**. Every
move is checked exactly, the box side fluctuates against a pressure ramped over
7 decades, and the system goes from fluid to glass to a jammed solid. This is
the protocol used to compress hard-polygon colloids. At present it improves
only the hardest small puzzles. The next step is to seed it with polycrystals.

## Soft-to-rigid compression

Next, the squares become soft: overlapping squares are penalised by the
squared penetration depth. The box is shrunk a little, the system relaxes
with L-BFGS (analytic gradients), and the smaller box is kept only if the
result is exactly overlap-free. Seeding with jittered packings and with
**vacancies** (packings of n+1 to n+3 with squares removed) lets the crystal
anneal its defects. This rediscovers the best-known n = 37 and 50 packings and
improves 60 puzzles directly, plus more through epitaxial growth.

## A two-level trigger for validity

At CMS, a fast Level-1 trigger rejects most events and the High-Level Trigger
makes the exact decision. The validator follows the same idea:

* **L1**: float64 Separating-Axis test, after re-reading the **15-decimal CSV
  strings** exactly as the metric does.
* **HLT**: every pair closer than 1e-11 is re-checked from the decimal strings
  at **60-digit precision**.

The writer dilates each packing by 2·10⁻¹⁰, so exact contacts survive the
float64 round trip.

## Results

| Range of n | Grid | This notebook |
|---|---|---|
| 1–100 | 7.673 | 6.375 |
| 101–300 | 7.253 | 5.624 |
| 301–600 | 7.029 | 5.520 |
| 601–1000 | 6.983 | 5.458 |
| **Total** | **28.938** | **22.977** |

Code (GPL-3.0), Docker image, CI and tests: see the GitHub repository
`brandosabatini/polycrystal-packing`.
