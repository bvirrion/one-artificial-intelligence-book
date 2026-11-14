"""Exercise 3: the page size of read: steps, calls and input tokens a question."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

for per_page in (1, 2, 3, 5, 10):
    steps = tokens = right = 0
    for task in tasks(200, seed=1):
        tr = run_agent(StandIn(), ToolRegistry(Library(per_page=per_page).tools()), task.text,
                       max_steps=40)
        steps, tokens, right = steps + len(tr.steps), tokens + tr.input_tokens, right + (tr.final == task.answer)
    print(f"{per_page:2} sentences a page: steps {steps / 200:5.2f}  tokens in {tokens / 200:6,.0f}  right {right}")
