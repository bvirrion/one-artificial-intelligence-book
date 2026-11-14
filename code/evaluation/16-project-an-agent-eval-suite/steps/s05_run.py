import tempfile
from dataclasses import replace
from pathlib import Path

from agents import AGENTS
from lab.agentsuite import run_suite
from lab.sandbox import Sandbox
from runs import results
from suite import load

print(f"{'agent':<12}{'success':<22}{'partial':>8}{'pass@5':>8}{'pass^5':>8}"
      f"{'steps':>7}{'calls':>7}{'tokens':>8}")
for name in ["null", "oracle", "careless", "test editor"]:
    res, cost = results(name), results(name).cost()
    print(f"{name:<12}{res.success().fmt():<22}{res.partial():>8.3f}{res.pass_at(5):>8.3f}"
          f"{res.pass_hat(5):>8.3f}{cost['steps']:>7.1f}{cost['tool_calls']:>7.1f}"
          f"{cost['input_tokens']:>8.0f}")


def shared(task, root):
    """The task with one workspace for all its trials: set up once, never reset."""
    sb, kept = Sandbox(Path(root) / task.id), []

    def setup(_, seed):
        if not kept:
            kept.append(task.setup(sb, seed))
        return kept[0]
    return replace(task, setup=setup, tools=lambda _, state: task.tools(sb, state),
                   grade=lambda _, state, tr: task.grade(sb, state, tr))


with tempfile.TemporaryDirectory() as d:
    once = run_suite([shared(t, d) for t in load()], AGENTS["careless"], trials=5)
fresh = results("careless")
for label, res in [("a fresh copy per trial", fresh), ("one workspace, never reset", once)]:
    by_trial = [sum(r["passed"] for r in res.records if r["trial"] == k) for k in range(5)]
    print(f"careless, {label}: success {res.success().fmt()}, pass^5 {res.pass_hat(5):.3f}")
    print(f"   tasks passed in trials 0 to 4: {by_trial}")
