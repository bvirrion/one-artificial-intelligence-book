"""A new file: Book 6's run directory, in a small local form: a manifest with the config, and a run log of one JSON
line per evaluation, written by lab.runlog. Each run has a folder; nothing yet knows which folders exist."""
import json
import tempfile
from pathlib import Path

from lab.runlog import RunLog, read_log
from tiny import train

with tempfile.TemporaryDirectory() as tmp:
    for name, lr in (("baseline", 3e-3), ("final_v2", 1e-2)):
        folder = Path(tmp) / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"config": {"lr": lr, "seed": 1, "steps": 200}}))
        with RunLog(folder / "log.jsonl") as log:
            train({"lr": lr}, lambda step, t, s, r, log=log: log.log(step, train=t, val=s), every=100)
    for folder in sorted(Path(tmp).iterdir()):
        files = sorted(p.name for p in folder.iterdir())
        val = read_log(folder / "log.jsonl")["val"]
        print(f"{folder.name:9} {files}  last val {val[-1]:.3f}")
