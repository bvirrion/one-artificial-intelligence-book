"""Exercise 2: the index file is deleted. Which questions can still be answered from the run directories alone, and
which cannot?"""
import tempfile
from pathlib import Path

from lab import tracker

with tempfile.TemporaryDirectory() as root:
    for name, lr in (("a", 1e-3), ("b", 3e-3), ("c", 1e-2)):
        tracker.start_run(root, name, {"lr": lr}, code=[]).finish()
    tracker.start_run(root, "d", {"lr": 3e-3}, code=[])  # still running, or crashed
    print("with the index:   ", [r["name"] for r in tracker.find_runs(root)])
    (Path(root) / "index.jsonl").unlink()
    names = sorted(r["name"] for r in tracker.find_runs(root))
    print("without the index:", names, "(in the order of their identifiers, sorted here)")
    print("lr = 0.003:", sorted(r["name"] for r in tracker.find_runs(root, lr=3e-3)))
    print("not finished:", [r["name"] for r in tracker.find_runs(root, status="running")])
