"""Exercise 8: an agent that reads each file once and remembers it, and one that also sends
only the last result of each tool, as tool-result clearing would; tokens a fixed bug."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import Fixer, localise_tool  # noqa: E402
from lab.agent import Call, message_tokens, run_agent  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402


class Remembers(Fixer):
    """The Fixer, but a file it has read once is not read again."""
    def attempt(self):
        action = super().attempt()
        read = getattr(self, "read", set())
        self.read = read
        if isinstance(action, Call) and action.name == "read_file":
            if action.args["path"] in read:
                return self.plan.pop(0)  # straight to the edit
            read.add(action.args["path"])
        return action


def last_only(messages):
    """The tokens sent if every tool result but the last of each tool were cleared."""
    last = {m.get("tool"): i for i, m in enumerate(messages) if m["role"] == "tool_result"}
    kept = [m if m["role"] != "tool_result" or last[m.get("tool")] == i
            else {**m, "content": "[cleared]"} for i, m in enumerate(messages)]
    return message_tokens(kept)


def agent_with(policy, count=message_tokens):
    def agent(live, sb):
        seen = {}
        tools = ToolRegistry(list(live.registry.tools) + [localise_tool(sb, seen)])
        return run_agent(policy(live, sb, seen), tools, live.instruction,
                         max_steps=live.budget.steps, count=count)
    return agent


TASKS = tasks()
for name, agent in (("reads every time", agent_with(Fixer)),
                    ("reads once", agent_with(Remembers)),
                    ("reads once, clears", agent_with(Remembers, last_only))):
    res = run_suite(TASKS, agent)
    passed = sum(r["passed"] for r in res.records)
    tokens = sum(r["input_tokens"] for r in res.records)
    print(f"{name:18}: passed {passed} of 24, {tokens / passed:,.0f} input tokens a "
          "fixed bug")
