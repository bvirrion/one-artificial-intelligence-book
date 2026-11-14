"""Exercise 7: wall time of the two-town questions, from their transcripts, if a model call
takes 1.0 s plus 0.5 ms an input token and a tool call 0.3 s: tools of one step run one after
the other (as run_agent does) or at once."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

batch = [t for t in tasks(300, seed=1) if len(t.needs) == 2]
for policy in (StandIn(), StandIn(parallel=True)):
    serial = overlapped = 0.0
    for task in batch:
        for s in run_agent(policy, ToolRegistry(Library().tools()), task.text).steps:
            model = 1.0 + 0.0005 * s.input_tokens
            serial += model + 0.3 * len(s.calls)
            overlapped += model + (0.3 if s.calls else 0.0)
    n = len(batch)
    print(f"parallel={policy.knobs['parallel']!s:5}  tools in turn {serial / n:5.2f} s  "
          f"tools at once {overlapped / n:5.2f} s")
