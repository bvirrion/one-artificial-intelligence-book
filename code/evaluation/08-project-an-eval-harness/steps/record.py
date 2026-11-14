"""Made A's recording once (recordings/A.jsonl): version A asked every suite, greedy, seed 0.
Run it again only to replace the recording; the chapter's steps replay the file."""
import json

from lab import harness as h
from suites import SUITES, load
from versions import RECORDING, lab_model

lines = []
for name in SUITES:
    res = h.run(load(name), lab_model("A", name), cache=False)
    lines += [json.dumps({"request": r["request"], "reply": r["reply"]}) for r in res.records]
RECORDING.parent.mkdir(exist_ok=True)
RECORDING.write_text("\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} replies recorded")
