"""Exercise 4: the stand-in's slip knob: the steps a question takes, and the share answered
within 10 steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

for slip in (0.0, 0.1, 0.3, 0.5):
    steps = sorted(len(run_agent(StandIn(slip=slip), ToolRegistry(Library().tools()), t.text,
                                 max_steps=100).steps) for t in tasks(200, seed=1))
    print(f"slip {slip:.1f}: mean {sum(steps) / 200:5.2f}  median {steps[100]:3}  "
          f"90th {steps[180]:3}  max {steps[-1]:3}  within 10 {sum(s <= 10 for s in steps) / 200:.3f}")
