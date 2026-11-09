"""One seed of a step's explore(), written to the cache. Usage: train.py STEP STEM SEED METHOD TV.

Runs the step's text above "# The training runs", then explore(seed) with the bonus that METHOD names in the step's
BONUSES (none for no bonus), and the noisy TV if TV is True. Writes STEM.json.
"""
import sys
from pathlib import Path

from lab.runcache import atomic_json, cache_dir

step, stem, seed, method, tv = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] == "True"
namespace = {"__name__": "training"}
exec(step.read_text().split("\n# The training runs")[0], namespace)
bonus = None if method == "none" else namespace["BONUSES"][method](tv)
atomic_json(namespace["explore"](seed, bonus, tv), cache_dir() / f"{stem}.json")
