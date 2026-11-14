"""Exercise 5: a token budget instead of a step budget, for the stand-in with slip 0.3."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

for budget in ({"max_steps": 10}, {"max_tokens": 1000}, {"max_tokens": 2000},
               {"max_tokens": 4000}):
    right = tokens = 0
    for task in tasks(200, seed=1):
        tr = run_agent(StandIn(slip=0.3), ToolRegistry(Library().tools()), task.text,
                       **{"max_steps": 100, **budget})
        right, tokens = right + (tr.final == task.answer), tokens + tr.input_tokens
    print(f"{budget!s:22} right {right / 200:.3f}  tokens in a task {tokens / 200:6,.0f}")
