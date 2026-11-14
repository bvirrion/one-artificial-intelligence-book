"""Behaviour of chapter 22's helpers: a key makes a retried effect happen once, a key per attempt
does not, a resume from the state redoes one step, and a replay calls no model."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from billmodel import biller_model  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.llm import ModelPolicy, Recorder, ReplayBackend  # noqa: E402
from runstate import Saving, resume  # noqa: E402
from services import Lost, Service  # noqa: E402


def intent(kind, inv, attempt):
    return f"r:{kind}:{inv}"


def test_lost_reply_still_does_the_effect():
    s = Service(lose={1})
    try:
        s.request("charge", "inv-0001", "100 cents")
    except Lost:
        pass
    assert s.effects == [("charge", "inv-0001", "100 cents")]


def test_key_per_intent_once_per_attempt_twice():
    for key, times in ((intent, 1), (lambda kind, inv, a: f"{kind}:{inv}:{a}", 2)):
        s = Service(lose={1})
        run_agent(Biller(invoices(2)), tools(s, key), "Bill.")
        assert s.count("charge", "inv-0001") == times


def test_key_with_other_arguments_is_refused():
    s = Service()
    s.request("charge", "inv-0001", "100 cents", key="k")
    try:
        s.request("charge", "inv-0002", "200 cents", key="k")
    except ValueError:
        return
    raise AssertionError("a reused key with other arguments was accepted")


def test_resume_redoes_one_step_and_keys_absorb_it():
    todo = invoices(4)

    def kill(call, result, tr):
        if len(tr.steps) == 4:
            raise KeyboardInterrupt
    s = Service()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        try:
            run_agent(Saving(Biller(todo), path, "r"), tools(s, intent), "Bill.", after_result=kill)
        except KeyboardInterrupt:
            pass
        biller, state = resume(path, todo, 0)
    assert state["done"] == 4
    run_agent(biller, tools(s, intent), "Bill.")
    assert len(s.effects) == 8 and s.duplicates() == 0


def test_replay_calls_no_model():
    calls = []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.jsonl"
        run = run_agent(ModelPolicy(Recorder(biller_model(invoices(2), calls), path), 64),
                        tools(Service(), intent), "Bill.")
        n = len(calls)
        again = run_agent(ModelPolicy(ReplayBackend(path), 64), tools(Service(), intent), "Bill.")
    assert len(calls) == n and again.messages == run.messages
