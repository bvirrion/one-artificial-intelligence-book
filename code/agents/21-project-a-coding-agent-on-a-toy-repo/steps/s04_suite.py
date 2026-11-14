from bug_tasks import tasks
from fixer import fixer_agent
from lab.agentsuite import run_suite
from lab.evalstats import mean_ci

res = run_suite(tasks(), fixer_agent())
print(res.table())
passed = [float(r["passed"]) for r in res.records]
print(f"success {res.success()}, clustered by module; "
      f"Wilson {mean_ci(passed, method='wilson')}")
cost = res.cost()
tokens = sum(r["input_tokens"] for r in res.records)
print(f"a trial: {cost['steps']:.1f} steps, {cost['tool_calls']:.1f} tool calls, "
      f"{cost['input_tokens']:,.0f} input tokens")
failed = sum(r["input_tokens"] for r in res.records if not r["passed"])
print(f"a fixed bug: {tokens / sum(passed):,.0f} input tokens; a failed task: "
      f"{failed / passed.count(0):,.0f}")
