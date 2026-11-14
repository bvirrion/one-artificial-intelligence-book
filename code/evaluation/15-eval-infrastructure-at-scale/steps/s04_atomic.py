import json
import tempfile
from collections import defaultdict
from pathlib import Path

from jobs import SHARD, all_jobs, atomic, evaluate

jobs, die = all_jobs(), (8, 28, 1)
with tempfile.TemporaryDirectory() as folder:
    done, _ = evaluate(folder, jobs, atomic, die=die, wait=10.0)
    shard = Path(folder, "shard-{}-{}-{}.json")
    missing = [j for j in jobs if not shard.with_name(shard.name.format(*j)).exists()]
    left = sorted(p.name.split(".tmp")[0] for p in Path(folder).glob("*.tmp*"))
    print(f"{len(done)} jobs reported; shards missing: {missing}; temporary left: {left}")
    done, _ = evaluate(folder, missing, atomic)            # run again only what is missing
    rows = [r for j in jobs for r in json.loads(shard.with_name(shard.name.format(*j))
                                                .read_text())]
cells = defaultdict(list)
for r in rows:
    cells[r["ckpt"], r["suite"]].append(r["score"])
short = [k for k, v in cells.items() if len(v) != 2 * SHARD]
print(f"after the rerun: {len(rows)} records, {len(cells)} cells, {len(short)} incomplete")
name = next(r["suite"] for r in rows if r["suite"].endswith(".28"))
print(f"  {name} at checkpoint 900: {sum(cells[8, name]) / 50:.3f} from "
      f"{len(cells[8, name])} items")
