"""Five seeds of a Pendulum step, written to the cache. Usage: pendulum.py STEP STEM [WHERE OLD NEW].

Runs the step's text above its last block (the lines after the final "\n\n\n"), with one line changed if given a
change: WHERE is "lab" for lab/rl_ppo.py as the step imports it, "step" for the step's text; OLD occurs once.
"""
import sys
import types
from pathlib import Path

import lab.rl_ppo
from lab.runcache import atomic_json, cache_dir

step, stem = Path(sys.argv[1]), sys.argv[2]
where, old, new = (sys.argv[3:6] + ["", "", ""])[:3]
text = step.read_text().rsplit("\n\n\n", 1)[0]
if where == "lab":
    source = Path(lab.rl_ppo.__file__).read_text()
    assert source.count(old) == 1, "the lab line to change is not there exactly once"
    mutated = types.ModuleType("lab.rl_ppo")
    exec(source.replace(old, new), mutated.__dict__)
    sys.modules["lab.rl_ppo"] = mutated
elif where == "step":
    assert text.count(old) == 1, "the step's line to change is not there exactly once"
    text = text.replace(old, new)
namespace = {"__name__": "pendulum"}
exec(text, namespace)
results = []
for seed in range(5):
    agent, norm, dashboard = namespace["train"](seed)
    results.append({"seed": seed, "return": namespace["mean_return"](agent, norm, seed, 50), "dashboard": dashboard})
    print(seed, results[-1]["return"], flush=True)
atomic_json(results, cache_dir() / f"{stem}.json")
