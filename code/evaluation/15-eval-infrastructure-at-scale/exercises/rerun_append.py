"""Exercise 6: the killed job run again with the naive writer, into the same results file."""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from jobs import all_jobs, append, evaluate  # noqa: E402

die = (8, 28, 1)
with tempfile.TemporaryDirectory() as folder:
    done, _ = evaluate(folder, all_jobs(), append, die=die, wait=10.0)
    evaluate(folder, [die], append)                       # the retry
    rows = [json.loads(line) for line in open(f"{folder}/results.jsonl")]
cell = [r for r in rows if r["ckpt"] == 8 and r["suite"].endswith(".28")]
twice = sum(n > 1 for n in Counter(r["item"] for r in cell).values())
print(f"cell records {len(cell)}, items recorded twice {twice}, "
      f"mean {sum(r['score'] for r in cell) / len(cell):.3f}")
