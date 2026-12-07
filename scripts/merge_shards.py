"""Merge fan-out shard results, build submission.csv and validate it.

usage: python scripts/merge_shards.py OUT_DIR shard1.json [shard2.json ...]
Keeps, for every n, the packing with the smallest side among data/soft.json
and all shards; writes OUT_DIR/soft_merged.json and OUT_DIR/submission.csv.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqpack.build import assemble, write_csv, predicted_score
from sqpack.validate import side_length, score_submission

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out_dir = sys.argv[1]
merged = json.load(open(os.path.join(R, "data", "soft.json")))
for f in sys.argv[2:]:
    for k, sq in json.load(open(f)).items():
        if k not in merged or side_length(*zip(*sq)) < side_length(*zip(*merged[k])) - 1e-12:
            merged[k] = sq
mpath = os.path.join(out_dir, "soft_merged.json")
json.dump(merged, open(mpath, "w"))
lib = assemble(os.path.join(R, "data", "polycrystal_sweep.json"), [os.path.join(R, "data", "jamming.json"), mpath])
print(f"predicted {predicted_score(lib):.10f}")
csv = os.path.join(out_dir, "submission.csv")
write_csv(lib, csv)
total, _ = score_submission(csv, verbose=True)
print(f"validated score {total:.10f}")
