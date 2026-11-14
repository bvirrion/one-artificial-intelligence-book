"""Exercise 2: a no-progress rule on what a call returned: stop when a call returns what the same
call returned before, against run_agent's rule on calls alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import Answer, run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402


def unstuck(policy):
    """The policy, unless its last call returned what the same call returned before."""
    def wrapped(messages, schemas):
        pairs = [(a["content"], b["content"]) for a, b in zip(messages, messages[1:], strict=False)
                 if a["role"] == "tool_call" and b["role"] == "tool_result"]
        if pairs and pairs[-1] in pairs[:-1]:
            return Answer("stuck")
        return policy(messages, schemas)
    return wrapped


batch = tasks(200, seed=1)
for name, make in (("calls alone, no_progress 2", lambda: (StandIn(), {"no_progress": 2})),
                   ("call and result", lambda: (unstuck(StandIn()), {}))):
    right = 0
    for task in batch:
        policy, rule = make()
        tr = run_agent(policy, ToolRegistry(Library().tools()), task.text, **rule)
        right += tr.final == task.answer
    print(f"{name:28} right {right} of {len(batch)}")
tr = run_agent(unstuck(StandIn(stop=False)), ToolRegistry(Library().tools()), batch[2].text)
print(f"never done, call and result: stops after {len(tr.steps)} steps, {tr.input_tokens:,} tokens")
