"""Chapter 21's machinery: the tasks, the visible-only grade, the localise tool, and the
agent on two tasks it fixes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import kinds, tasks, visible_only  # noqa: E402
from fixer import fixer_agent, localise_tool  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.sandbox import Sandbox  # noqa: E402

TASKS = {t.id: t for t in tasks()}


def test_tasks():
    assert len(TASKS) == 24 and len({t.meta["cluster"] for t in TASKS.values()}) == 5
    assert sum(kinds(TASKS.values()).values()) == 24
    assert all(t.meta["protected"] and t.budget.steps == 60 for t in TASKS.values())


def test_localise_finds_the_bug(tmp_path):
    toyrepo.make_repo(tmp_path, ["stats_change_base"])
    seen = {}
    text = localise_tool(Sandbox(tmp_path), seen).fn({})
    assert text.splitlines()[0] == "1.00 shop/stats.py:26" and seen["report"].failed


def test_agent_fixes_and_visible_only_agrees():
    pick = [TASKS["stats_change_base"], TASKS["stats_clamp_swapped"]]
    res = run_suite(pick, fixer_agent())
    assert all(r["passed"] and not r["violations"] for r in res.records)
    assert res.transcript("stats_change_base").stop == "answer"
    mutant = run_suite([visible_only(t) for t in pick], fixer_agent())
    assert all(r["passed"] for r in mutant.records)
