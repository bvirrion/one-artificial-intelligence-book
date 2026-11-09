"""Exercise 3: two runs with the same config and seed, then the same again with two threads. What does diff_runs
report, and do the losses differ?"""
import sys
import tempfile
from pathlib import Path

import torch
from lab import tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from tiny import DEFAULT, train  # noqa: E402

with tempfile.TemporaryDirectory() as root:
    vals = {}
    for name, threads in (("first", 1), ("again", 1), ("two threads", 2)):
        torch.set_num_threads(threads)
        run = tracker.start_run(root, name, {**DEFAULT, "steps": 100})
        train({**DEFAULT, "steps": 100}, lambda step, t, s, r, name=name: vals.update({name: s}), every=100)
        run.finish()
    torch.set_num_threads(1)
    records = {r["name"]: r for r in tracker.find_runs(root)}
    for other in ("again", "two threads"):
        print(f"first vs {other}: differences {tracker.diff_runs(records['first'], records[other])};"
              f" val {vals['first']:.10f} vs {vals[other]:.10f}")
