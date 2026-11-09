"""The same events as one JSON object per line: every field named, so a program can ask questions of the logs."""
import json
import tempfile

from ranks import run
from telemetry import log_line

folder = tempfile.TemporaryDirectory()


def hook(rank, step, info, group):
    with open(f"{folder.name}/rank{rank}.jsonl", "a") as f:
        f.write(log_line(rank=rank, step=step, **{k: round(v, 6) for k, v in info.items()}))


run(29940, steps=200, hook=hook)
events = [json.loads(line) for r in range(4) for line in open(f"{folder.name}/rank{r}.jsonl")]
print("first line of rank 0:", open(f"{folder.name}/rank0.jsonl").readline().strip())
slowest = {}
for e in events:  # which rank spent longest in backward, step by step?
    if e["backward"] > slowest.get(e["step"], (0, None))[0]:
        slowest[e["step"]] = (e["backward"], e["rank"])
counts = [sum(r == rank for _, r in slowest.values()) for rank in range(4)]
print(f"{len(events)} events; the slowest backward was on ranks 0-3 this many times: {counts}")
folder.cleanup()
