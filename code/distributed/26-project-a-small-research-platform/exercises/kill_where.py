"""Exercise 5: the same run killed at four different steps, with a checkpoint every ten. The steps done twice, and
the weights at the end."""
import tempfile
from pathlib import Path

from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=4)
    plain = queue.submit(None)
    killed = {k: queue.submit(None, kill_at=k) for k in (31, 39, 40, 41)}
    queue.run()
    print(f"untouched: weights {tracker.load_run(tmp, plain)['result']['digest']}")
    for k, run_id in killed.items():
        lines, _ = tracker.read_lines(Path(tmp) / run_id / "metrics.jsonl")
        # the second attempt's first line is ten steps after the checkpoint it resumed from: both come every ten
        resumed = min(r["step"] for r in lines if r["attempt"] == 2 and "loss" in r) - 10
        print(f"killed at {k}: resumed from step {resumed}, steps done twice: {k - resumed},"
              f" weights {tracker.load_run(tmp, run_id)['result']['digest']}")
