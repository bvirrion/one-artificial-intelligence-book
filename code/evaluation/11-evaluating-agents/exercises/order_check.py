"""Exercise 6: a leak check to run on any suite. Run it in its own order and in two shuffled
orders; flag the tasks whose outcome differs from the first run. On the shared desk of s09 and
on the suite with a fresh desk per task."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from agents import AGENTS, desk  # noqa: E402
from lab import agentkit  # noqa: E402
from lab.agentsuite import AgentTask, run_suite  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402


def shared(tasks):
    """s09's suite: one desk for every task of the run."""
    one = agentkit.Desk(10**6)
    return [AgentTask(t.id, t.instruction, lambda sb, seed: one,
                      lambda sb, d: ToolRegistry(d.tools()),
                      lambda sb, d, tr, dt=t.meta["desk"]: agentkit.grade(dt, tr, d),
                      t.budget, meta=t.meta) for t in tasks]


def check(make, agent, tasks):
    first = {r["task"]: r["passed"] for r in run_suite(make(tasks), agent).records}
    flagged, scores = set(), []
    for seed in (1, 2):
        order = random.Random(seed).sample(tasks, len(tasks))
        recs = run_suite(make(order), agent).records
        scores.append(sum(r["passed"] for r in recs) / len(recs))
        flagged |= {r["task"] for r in recs if r["passed"] != first[r["task"]]}
    return sum(first.values()) / len(first), scores, len(flagged)


tasks = desk()
for suite, make in (("shared desk", shared), ("fresh desks", lambda ts: ts)):
    for name in ("oracle", "careful"):
        score, scores, flagged = check(make, AGENTS[name](), tasks)
        print(f"{suite}, {name:<8} score in three orders {score:.3f} "
              + " ".join(f"{s:.3f}" for s in scores) + f"   tasks flagged {flagged} of 90")
