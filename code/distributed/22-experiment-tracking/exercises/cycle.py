"""Exercise 7: a parent pointer edited by hand makes two runs each other's parent. What does lineage do?"""
import json
import tempfile
from pathlib import Path

from lab import tracker

with tempfile.TemporaryDirectory() as root:
    a = tracker.start_run(root, "a", {}, code=[])
    b = tracker.start_run(root, "b", {}, code=[], parent=a.id)
    print("lineage of b:", [name for _, name, _ in tracker.lineage(root, b.id)])
    record = json.loads((Path(root) / a.id / "run.json").read_text())
    record["parent"] = b.id  # the edit
    (Path(root) / a.id / "run.json").write_text(json.dumps(record))
    try:
        tracker.lineage(root, b.id)
    except ValueError as e:
        print("ValueError:", str(e).replace(a.id, "<a>").replace(b.id, "<b>"))
