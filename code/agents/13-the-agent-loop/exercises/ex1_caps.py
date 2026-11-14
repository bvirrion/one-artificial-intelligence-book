"""Exercise 1: what a run that never ends costs, by step cap: input tokens in all and the last
prompt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

task = tasks(3, seed=1)[2]
for cap in (10, 20, 50, 100):
    tr = run_agent(StandIn(stop=False), ToolRegistry(Library().tools()), task.text, max_steps=cap)
    print(f"cap {cap:3}: input tokens in all {tr.input_tokens:9,}  last prompt {tr.steps[-1].input_tokens:6,}")
