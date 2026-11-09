"""The acceptance run of a step: ten seeds, written to the cache. Usage: acceptance.py STEP STEM [WHERE OLD NEW].

Runs the step's text above "# The acceptance run". A mutant changes one line: WHERE is "lab" for lab/rl_ppo.py as
the step imports it, "step" for the step's own text; OLD must occur exactly once.
"""
import sys
import types
from pathlib import Path

import lab.rl_ppo
from lab.runcache import atomic_json, cache_dir

step, stem = Path(sys.argv[1]), sys.argv[2]
where, old, new = (sys.argv[3:6] + ["", "", ""])[:3]
text = step.read_text().split("\n# The acceptance run")[0]
if where == "lab":
    source = Path(lab.rl_ppo.__file__).read_text()
    assert source.count(old) == 1, "the lab line to change is not there exactly once"
    mutated = types.ModuleType("lab.rl_ppo")
    exec(source.replace(old, new), mutated.__dict__)
    sys.modules["lab.rl_ppo"] = mutated
elif where == "step":
    assert text.count(old) == 1, "the step's line to change is not there exactly once"
    text = text.replace(old, new)
namespace = {"__name__": "acceptance"}
exec(text, namespace)
results = []
for seed in range(10):
    agent, dashboard = namespace["train"](seed)
    value, earned = namespace["critic_check"](agent, seed)
    results.append({"seed": seed, "greedy": namespace["greedy_return"](agent, seed, 100), "value": value,
                    "earned": earned, "dashboard": dashboard})
    print(seed, results[-1]["greedy"], value, earned, flush=True)
atomic_json(results, cache_dir() / f"{stem}.json")
