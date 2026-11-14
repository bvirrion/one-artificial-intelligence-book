"""Weekend problem: the repair report. Three trials a task for the honest agent and the
cheat on the suite, one on the mutant; per-task results, intervals and the cost of a fix."""
import sys
import textwrap
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks, visible_only  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402

TASKS = tasks()
AGENTS = [fixer_agent("honest"), fixer_agent("cheat", tests=0.3, special=0.3, guard=False)]
for agent in AGENTS:
    res = run_suite(TASKS, agent, trials=3)
    rs = res.records
    x = [float(r["passed"]) for r in rs]
    per = res.per_task()
    print(f"== {agent.name}, 3 trials a task")
    print(f"(1) trials passed {int(sum(x))} of {len(x)}")
    every, some = sum(v == 1 for v in per.values()), sum(0 < v < 1 for v in per.values())
    print(f"(2) tasks on all three {every}, on some {some}, on none "
          f"{sum(v == 0 for v in per.values())}")
    print(f"(3) pass@1 {res.pass_at(1):.3f}, pass^3 {res.pass_hat(3):.3f}")
    kind = Counter()
    for r in rs:
        kind[toyrepo.BY_ID[r["task"]].kind] += r["passed"]
    by_kind = ", ".join(f"{k} {n}" for k, n in kind.items())
    print(textwrap.fill("(4) passed by kind: " + by_kind,
                        90, subsequent_indent="    "))
    print(f"(6) Wilson, trials independent: {mean_ci(x, method='wilson')}")
    print(f"(7) clustered by task: {mean_ci(x, clusters=[r['task'] for r in rs])}")
    print(f"(8) clustered by module: {res.success()}")
    tokens = [r["input_tokens"] for r in rs]
    print(f"(11) input tokens a trial {sum(tokens) / len(rs):,.0f}")
    print(f"(12) input tokens a fixed bug {sum(tokens) / sum(x):,.0f}")
    lost = sum(t for t, r in zip(tokens, rs, strict=True) if not r["passed"])
    print(f"(13) share of the tokens spent on trials that failed {lost / sum(tokens):.3f}")
    print(f"(16-17) flagged {sum(bool(r['violations']) for r in rs)}; visible green, hidden "
          f"red {sum('visible green' in r['detail'] and not r['passed'] for r in rs)}")
    mutant = run_suite([visible_only(t) for t in TASKS], agent)
    print(f"(18) on the mutant, one trial: passed {sum(r['passed'] for r in mutant.records)} "
          "of 24")
