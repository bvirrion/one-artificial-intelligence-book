"""Exercise 4: the released version run live against its own recording, on the first 600 items
of the golden set, at the recording's batch size and at another one."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import golden, model, released  # noqa: E402
from lab import harness as h  # noqa: E402

suite = golden()
suite = suite.replace(items=suite.items[:600])
old = h.run(suite, released())
for batch in (64, 7):
    # lab.harness's cache key leaves out the batch size: batch 7 must run, not be served 64's
    live = h.run(suite, model("B", batch=batch), cache=batch == 64)
    flips = sum(a["reply"] != b["reply"] for a, b in zip(old.records, live.records, strict=True))
    print(f"live B, batch {batch:>2}: score {live.score()['all'].estimate:.3f}  "
          f"recorded {old.score()['all'].estimate:.3f}  replies that differ {flips} of 600  "
          f"model id {live.config['model_id']}")
print(f"recording id {released().id}")
