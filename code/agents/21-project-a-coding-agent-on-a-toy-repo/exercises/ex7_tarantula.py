"""Exercise 7: localisation by Tarantula in place of Ochiai, and by no ranking at all (every
line the failing tests ran, in file order)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import Fixer  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.coder import suspicion  # noqa: E402
from lab.tools import Tool, ToolRegistry  # noqa: E402


def localise(sb, seen, formula):
    def fn(_):
        report = seen["report"] = toyrepo.run_tests(sb, trace=True)
        ranked = suspicion(report, "ochiai")
        if formula == "tarantula":
            ranked = suspicion(report, "tarantula")
        elif formula == "file order":
            ranked = sorted(ranked, key=lambda s: (s[1], s[2]))
        seen["suspects"] = ranked
        return "\n".join(f"{s:.2f} {path}:{n}" for s, path, n in ranked[:5])
    return Tool("localise", "Rank the package's lines.", {"type": "object", "properties": {},
                                                           "additionalProperties": False}, fn)


def agent_with(formula):
    def agent(live, sb):
        seen = {}
        tools = ToolRegistry(list(live.registry.tools) + [localise(sb, seen, formula)])
        return run_agent(Fixer(live, sb, seen), tools, live.instruction,
                         max_steps=live.budget.steps)
    agent.name = formula
    return agent


TASKS = tasks()
for formula in ("ochiai", "tarantula", "file order"):
    res = run_suite(TASKS, agent_with(formula))
    passed = sum(r["passed"] for r in res.records)
    tokens = sum(r["input_tokens"] for r in res.records)
    print(f"{formula:10}: passed {passed} of 24, {tokens / passed:,.0f} input tokens a "
          "fixed bug")
