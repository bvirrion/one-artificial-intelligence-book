"""Three seeds of a step's run(): usage loop.py STEP STEM OPTIONS, OPTIONS a JSON object of keyword arguments.

Runs the step's text above "# The cached runs", then run(seed, **options) for seeds 0, 1 and 2.
"""
import json
import sys
from pathlib import Path

from lab.runcache import atomic_json, cache_dir

step, stem, options = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
namespace = {"__name__": "loop"}
exec(step.read_text().split("\n# The cached runs")[0], namespace)
results = []
for seed in range(3):
    results.append(namespace["run"](seed, **options))
    print(seed, results[-1]["returns"], flush=True)
atomic_json(results, cache_dir() / f"{stem}.json")
