"""A new file: what a run produced, recorded by path and hash, and where a run came from. A run trains and saves; a
second run starts from its checkpoint, with the first as its parent; the lineage is read back, and a checkpoint
changed after the fact is caught by its hash."""
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from lab import tracker
from s05_query import CORPUS
from tiny import DEFAULT, fresh, train

with tempfile.TemporaryDirectory() as root:
    first = tracker.start_run(root, "pretrain", DEFAULT, data=[CORPUS])
    model, opt, g = train(DEFAULT)
    path = first.dir / "final.pt"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "data": g.get_state()}, path)
    first.artifact(path, step=DEFAULT["steps"])
    first.finish()

    config = {**DEFAULT, "lr": 1e-3, "steps": 300, "from": "pretrain/final.pt"}
    second = tracker.start_run(root, "continue", config, data=[CORPUS], parent=first.id)
    saved = torch.load(path)
    model, opt, g = fresh(config)
    model.load_state_dict(saved["model"])
    train(config, start=DEFAULT["steps"], state=(model, opt, g))
    second.finish()

    print("lineage:", [(name, data) for _, name, data in tracker.lineage(root, second.id)])
    recorded, _ = tracker.read_lines(first.dir / "artifacts.jsonl")
    print("artifact:", Path(recorded[0]["path"]).name, recorded[0]["bytes"], "bytes, step", recorded[0]["step"])
    ok = hashlib.sha256(path.read_bytes()).hexdigest() == recorded[0]["sha256"]
    print("the file still matches its hash:", ok)
    with open(path, "ab") as f:
        f.write(b"\0")
    ok = hashlib.sha256(path.read_bytes()).hexdigest() == recorded[0]["sha256"]
    print("after one byte is appended:", ok)
    print("the second run's parent:", json.loads((second.dir / "run.json").read_text())["parent"] == first.id)
