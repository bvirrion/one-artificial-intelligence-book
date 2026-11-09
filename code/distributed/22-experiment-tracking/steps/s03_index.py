"""A new file: lab.tracker. start_run gives each run an identifier, a directory and a line in the root's index; six
runs of a small sweep, then the index read back."""
import tempfile

from lab import tracker
from tiny import DEFAULT, train

with tempfile.TemporaryDirectory() as root:
    for lr in (1e-3, 3e-3, 1e-2):
        for seed in (1, 2):
            config = {**DEFAULT, "lr": lr, "seed": seed}
            run = tracker.start_run(root, f"lr{lr}-s{seed}", config)
            train(config, lambda step, t, s, r, run=run: run.log(step, train=t, val=s), every=100)
            run.finish()
    events, torn = tracker.read_lines(f"{root}/index.jsonl")
    print(f"{len(events)} index lines, {torn} torn; events: {sorted({e['event'] for e in events})}")
    print("runs:", [e["name"] for e in events if e["event"] == "finished"])
    print("identifiers:", sorted(len(e["run"]) for e in events if e["event"] == "finished"), "hex digits each")
