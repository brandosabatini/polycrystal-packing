"""Build a self-contained Kaggle notebook from the package sources."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [md(open(os.path.join(ROOT, "notebooks", "WRITEUP.md")).read())]
cells.append(code("import os, sys\nos.makedirs('sqpack', exist_ok=True); os.makedirs('data', exist_ok=True)\n!pip -q install mpmath numba 2>/dev/null || true"))
for mod in ["__init__", "validate", "polycrystal", "jamming", "soft", "sweep", "build"]:
    src = open(os.path.join(ROOT, "sqpack", mod + ".py")).read()
    cells.append(code(f"%%writefile sqpack/{mod}.py\n" + src))
for f in ["jamming.json", "soft.json"]:
    cells.append(code(f"%%writefile data/{f}\n" + open(os.path.join(ROOT, "data", f)).read()))
cells.append(md("## 1. Polycrystal sweep (about 5 minutes on Kaggle's 4 CPUs)"))
cells.append(code("!python -m sqpack.sweep data/polycrystal_sweep.json 1 31"))
cells.append(md("## 2. Compose (drop + epitaxial growth), write the CSV and validate exactly"))
cells.append(code("!python -m sqpack.build data/polycrystal_sweep.json data/jamming.json,data/soft.json submission.csv\n!python -m sqpack.validate submission.csv | tail -3"))
cells.append(md("## 3. Look at a few packings"))
cells.append(code('''import matplotlib.pyplot as plt, matplotlib.patches as mp, math
from sqpack.validate import read_submission, corners
D = read_submission('submission.csv')
fig, axs = plt.subplots(1, 4, figsize=(20, 5))
for ax, n in zip(axs, [10, 40, 85, 230]):
    xs, ys, an, _, _ = D[n]
    for C, a in zip(corners(xs, ys, an), an):
        ax.add_patch(mp.Polygon(C, closed=True, fc='#d9534f' if abs(a) > 1e-9 else '#5b8def', ec='k', lw=0.4))
    ax.set_aspect('equal'); ax.autoscale(); ax.set_title(f'n={n}'); ax.axis('off')
plt.show()'''))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(ROOT, "notebooks", "polycrystal-packing.ipynb"), "w"), indent=1)
print("ok")
