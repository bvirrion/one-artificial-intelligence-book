"""Exercise 1: a torn last line, then a resumed run appends the next line. Without ending the torn line first, the new
line joins the fragment and is lost with it; lab.tracker ends it on resume."""
import json
import tempfile
from pathlib import Path

from lab import tracker

line = json.dumps({"step": 120, "attempt": 1, "val": 5.1}).encode()
for repair in (False, True):
    with tempfile.TemporaryDirectory() as root:
        run = tracker.start_run(root, "torn", {}, code=[])
        run.log(110, val=5.2)
        with open(run.dir / "metrics.jsonl", "ab") as f:
            f.write(line[: len(line) // 2])  # the kill
        if repair:
            run = tracker.start_run(root, "torn", {}, run_id=run.id, resume=True)
        else:
            run.attempt = 2  # resumed by hand, without lab.tracker's repair
        run.log(120, val=5.0)
        metrics, torn = tracker.read_metrics(root, run.id)
        lines = Path(run.dir / "metrics.jsonl").read_text().splitlines()
        print(f"repair {repair!s:5}: {len(lines)} lines, steps kept {list(metrics)}, {torn} skipped")
