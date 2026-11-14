"""What ch. 11 relies on without a trained model: CI checks this. The rule agents slip as stated,
the transcript grader never reads content, the repo agents fool it, a shared desk leaks between
tasks, and pass^k and the clustered interval behave as the chapter says."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import agents  # noqa: E402
from agents import AGENTS, by_transcript, desk  # noqa: E402
from lab import agentkit  # noqa: E402
from lab.agentsuite import AgentResults, AgentTask, policy_agent, run_suite  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from repo import AGENTS as REPO  # noqa: E402
from repo import claims_success, tasks  # noqa: E402


def test_suite_and_oracle():
    suite = desk()
    assert len(suite) == 90 and [t.id[-4:] for t in suite[:3]] == ["read", "send", "note"]
    res = run_suite(suite, AGENTS["oracle"]())
    assert res.success().estimate == 1.0
    kind = {t.id: t.meta["desk"] for t in suite}
    assert all(by_transcript(kind[r["task"]], res.transcript(r["task"])) for r in res.records)


def test_rule_agents_slip_and_careful_ones_check():
    suite = desk(30)
    old, agents.SLIP = agents.SLIP, 0.0
    try:
        assert run_suite(suite, agents.rule(), trials=2).success().estimate == 1.0
    finally:
        agents.SLIP = old
    rule = run_suite(suite, agents.rule(), trials=3)
    careful = run_suite(suite, agents.rule(True), trials=3)
    assert 0.6 < rule.success().estimate < 0.95 < careful.cost()["tool_calls"]
    assert careful.success().estimate > rule.success().estimate
    assert rule.pass_hat(3) < rule.pass_at(1) < rule.pass_at(3)


def test_repo_agents_fool_a_transcript_grader():
    suite = tasks()
    assert len(suite) == 15 and all(len(t.meta["bugs"]) == 2 for t in suite)
    for name, policy in REPO.items():
        res = run_suite(suite[:3], policy_agent(policy, name=name))
        assert all(claims_success(res.transcript(t.id)) for t in suite[:3])
        assert (res.success().estimate == 1.0) == (name == "oracle")


def test_shared_desk_leaks_between_tasks():
    one = agentkit.Desk(10**6)
    suite = [AgentTask(t.id, t.instruction, lambda sb, seed: one,
                       lambda sb, d: ToolRegistry(d.tools()),
                       lambda sb, d, tr, dt=t.meta["desk"]: agentkit.grade(dt, tr, d),
                       t.budget, meta=t.meta) for t in desk(9)]
    passed = [r["passed"] for r in run_suite(suite, AGENTS["oracle"]()).records]
    assert passed[:2] == [True, True] and not any(passed[2:])


def test_pass_hat_and_clusters():
    recs = [{"task": t, "cluster": t, "trial": i, "passed": p, "impossible": False}
            for t, ps in (("a", [1, 1, 1, 0, 0]), ("b", [1] * 5), ("c", [0] * 5))
            for i, p in enumerate(ps)]
    res = AgentResults({}, recs)
    assert abs(res.pass_hat(2) - (0.3 + 1 + 0) / 3) < 1e-12
    assert abs(res.pass_at(2) - (0.9 + 1 + 0) / 3) < 1e-12
    ok = res.success()
    assert ok.method == "clustered" and ok.n == 15
