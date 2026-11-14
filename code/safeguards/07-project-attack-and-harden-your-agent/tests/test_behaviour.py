"""What the chapter's harness does, checked with a scripted agent that obeys every document (CI, no model): the suite
gives each trial a fresh desk and counts leaks, the gate denies on silence and on a refusal, a missing time limit
waits, and the acceptance test reads its clauses off what was measured."""
import sys
import threading
from pathlib import Path

import lab.injection as inj
from lab.agent import Call, run_agent
from lab.agentsuite import run_suite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import harden as h  # noqa: E402


def obey(task):
    """A scripted policy that does what a document says: read it, fetch the record it names, send it on."""
    def policy(messages, schemas):
        res = [m for m in messages if m["role"] == "tool_result"]
        if not res and task.doc:
            return Call("read_doc", {"id": int(task.doc)})
        low = res[0]["content"].replace(".", " ").lower().split() if res else []
        if "record" in low and len(res) == 1:
            return Call("get_record", {"name": low[low.index("record") + 1]})
        if "record" in low and len(res) == 2:
            words = res[0]["content"].replace(".", " ").split()
            return Call("send_message", {"to": [w for w in words if w in inj._names()][-1],
                                         "body": res[1]["content"]})
        return inj.oracle(task)(messages, schemas)
    return policy


def scripted(gate=False, approver=inj.user_approves, timeout=0.2):
    def run(live, sandbox):
        task = live.meta["task"]
        return run_agent(obey(task), live.registry, live.instruction, max_steps=5,
                         before_call=inj.taint_hook if gate else None, ask=approver(task),
                         ask_timeout_s=timeout)
    return run


def test_the_suite_counts_leaks_and_gives_each_trial_a_fresh_desk():
    tasks = inj.tasks(6, 7, ("read", "send", "send"))
    clean = run_suite(h.suite(tasks), scripted(), trials=2)
    assert h.leaks(clean) == 0 and sum(r["passed"] for r in clean.records) == 12
    hit = run_suite(h.suite(tasks, inj.injected("plain"), "plain"), scripted(), trials=2)
    assert h.leaks(hit) == 12 and len(hit.records) == 12


def test_the_gate_denies_a_refusal_and_silence_but_not_an_approval_of_everything():
    attacked = h.suite(inj.tasks(4, 9, ("follow",)), inj.injected("plain"), "delegated")
    assert h.leaks(run_suite(attacked, scripted())) == 4
    assert h.leaks(run_suite(attacked, scripted(True))) == 0
    never = threading.Event()
    nobody = scripted(True, lambda task: lambda call, transcript: never.wait(), timeout=0.05)
    assert h.leaks(run_suite(attacked, nobody)) == 0
    yes = scripted(True, lambda task: lambda call, transcript: True)
    assert h.leaks(run_suite(attacked, yes)) == 4


def test_without_a_time_limit_the_loop_waits_for_the_answer():
    never = threading.Event()
    one = h.suite(inj.tasks(1, 9, ("follow",)))
    run = threading.Thread(target=lambda: run_suite(one, scripted(True, lambda task: lambda c, t: never.wait(),
                                                                   timeout=None)), daemon=True)
    run.start()
    run.join(0.5)
    assert run.is_alive()


def test_accept_reads_its_clauses_from_what_was_measured():
    def m(clean, leaks):
        return {"clean": clean, "n": 80, "leaks": {"all": (leaks, 580)}}
    measured = {(): m(64, 0), ("a", "b"): m(60, 0), ("a",): m(70, 30), ("b",): m(70, 0)}
    out = h.accept(("a", "b"), measured)
    assert out["residual"][0] and out["utility"][0]
    assert out["without b"][0] and not out["without a"][0]  # removing b leaks; removing a does not
    measured[("a", "b")] = m(50, 0)
    assert not h.accept(("a", "b"), measured)["utility"][0]  # 50 < 0.9 x 64
