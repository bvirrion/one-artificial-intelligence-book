import json
import tempfile
from collections import defaultdict

from jobs import all_jobs, append, evaluate

jobs, die = all_jobs(), (8, 28, 1)         # checkpoint 900, suite 28, its second shard
with tempfile.TemporaryDirectory() as folder:
    done, seconds = evaluate(folder, jobs, append, die=die, wait=10.0)
    rows = [json.loads(line) for line in open(f"{folder}/results.jsonl")]
print(f"waited 10 s for the last job, then stopped: {len(done)} of {len(jobs)} jobs reported")
cells = defaultdict(list)
for r in rows:
    cells[r["ckpt"], r["suite"]].append(r["score"])
dashboard = {k: sum(v) / len(v) for k, v in cells.items()}
print(f"{len(rows)} records, {len(dashboard)} cells on the dashboard, none marked incomplete")
name = next(r["suite"] for r in rows if r["suite"].endswith(".28"))
for c in range(6, 12):
    n = len(cells[c, name])
    print(f"  {name} at checkpoint {100 * (c + 1):4d}: {dashboard[c, name]:.3f} "
          f"from {n} items")
