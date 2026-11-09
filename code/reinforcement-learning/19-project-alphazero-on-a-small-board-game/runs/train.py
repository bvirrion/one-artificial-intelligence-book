"""One seed of a step's AlphaZero loop, written to the cache. Usage: train.py STEP STEM SEED [OLD NEW].

Runs the step's text above "# The training runs", with one line changed if given OLD and NEW (OLD must occur exactly
once), then alphazero(seed). Writes STEM.pt, the net's weights (kept in the local cache only), and STEM.json, the log.
"""
import sys
from pathlib import Path

from lab.runcache import atomic_json, atomic_save, cache_dir

step, stem, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
old, new = (sys.argv[4:6] + ["", ""])[:2]
text = step.read_text().split("\n# The training runs")[0]
if old:
    assert text.count(old) == 1, "the line to change is not there exactly once"
    text = text.replace(old, new)
namespace = {"__name__": "training"}
exec(text, namespace)
log = []
net = namespace["alphazero"](seed, log=lambda *row: log.append(row))
atomic_save(net.state_dict(), cache_dir() / f"{stem}.pt")
atomic_json(log, cache_dir() / f"{stem}.json")
