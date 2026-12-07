# Kaggle CPU notebook cell for one fan-out shard. Set SHARD to 0, 1 or 2.
SHARD, NSHARDS, HOURS = 0, 3, 11.0
import os, subprocess
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
subprocess.run("git clone --depth 1 https://github.com/brandosabatini/polycrystal-packing /kaggle/working/pp", shell=True, check=True)
subprocess.run("pip -q install mpmath numba scipy", shell=True)
subprocess.run(f"cd /kaggle/working/pp && python scripts/fanout.py {SHARD} {NSHARDS} {HOURS} /kaggle/working/soft_shard{SHARD}.json", shell=True)
