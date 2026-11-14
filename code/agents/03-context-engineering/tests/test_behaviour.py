"""What chapter 3's steps claim, with no model: the stand-in API refuses turn 25; front truncation fits and drops the
rule, pinning keeps it; the builder never drops a pinned item, keeps a call with its result and respects section
budgets; the passages after the history make the cache serve more; clearing saves tokens and loses facts; the
stand-in summariser keeps what its knob says and compaction never touches a pinned item. Step 9 runs on a STAND-IN
for ASSISTANT that follows a rule only when the rule's text is in its prompt."""
import io
import random
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from lab.chat import load_tokenizer
from lab.context import (
    Item,
    Section,
    StandInSummariser,
    agent_session,
    answerable,
    build_context,
    clear_results,
    compact,
    cost,
    kept_items,
    obeys,
    run_policy,
    total,
)
from lab.llm import APIError

HERE = Path(__file__).resolve().parents[1]
TOK = load_tokenizer()
BUDGET = 8192 - 256


def load(path, name="test"):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / path), run_name=name)


def test_the_stand_in_api_refuses_turn_25():
    with pytest.raises(APIError, match="prompt is 8025 tokens"):
        load("steps/s02_overflow.py")


def test_truncation_fits_and_drops_the_rule_and_pinning_keeps_it():
    g = load("steps/s03_truncate.py")
    session = g["session"]
    for turn in (25, 30, 40):
        fixed, history = g["truncated"](turn)
        assert total(TOK, fixed + history) <= BUDGET and not obeys(fixed + history, session)
        items = kept_items(session.sections(turn), BUDGET, TOK)
        assert total(TOK, items) <= BUDGET and obeys(items, session)


def test_the_builder_keeps_pins_pairs_and_section_budgets():
    rng = random.Random(0)
    for trial in range(20):
        session = agent_session(seed=trial + 1, turns=20)
        sections = session.sections(rng.randrange(5, 21))
        budget = rng.randrange(1500, 6000)
        messages, report = build_context(sections, budget, TOK)
        kept = kept_items(sections, budget, TOK)
        assert [it.message() for it in kept] == messages
        assert all(it.pinned is False for it in report.dropped)
        assert report.fits == (report.total <= budget) and report.fits
        calls = {it.turn for it in kept if it.kind == "call"}
        results = {it.turn for it in kept if it.kind == "result"}
        assert calls == results
        for s in sections:
            if s.budget is not None:
                assert report.tokens[s.name] <= s.budget


def test_pinned_items_that_do_not_fit_are_reported_not_dropped():
    big = Item("system", "word " * 400, 0, True, (), "system")
    _, report = build_context([Section("system", [big], priority=9)], 100, TOK)
    assert not report.fits and not report.dropped


def test_the_passages_after_the_history_are_served_more():
    g = load("steps/s05_order.py")
    first = g["bill"](g["STABLE"] + ["retrieved", "history"])
    last = g["bill"](g["STABLE"] + ["history", "retrieved"])
    assert sum(r[1] for r in first) == sum(r[1] for r in last)
    assert sum(r[2] for r in last) > 5 * sum(r[2] for r in first)


def test_clearing_saves_tokens_and_loses_facts():
    session = agent_session(seed=1)
    history = session.history(40)
    cleared = clear_results(history, 6, 40)
    assert len(cleared) == len(history)
    assert all(it.kind == "stub" for it in cleared if it.turn < 34 and it.role == "tool_result")
    assert all(a is b for a, b in zip(history, cleared, strict=True) if a.kind != "result" or a.turn >= 34)
    assert sum(cost(TOK, it) for it in cleared) < sum(cost(TOK, it) for it in history) / 2
    assert len({f for it in cleared for f in it.facts}) < len({f for it in history for f in it.facts})


def test_the_summariser_keeps_what_its_knob_says():
    facts = {f"F{i}": f"The code of box {i} is {1000 + i}." for i in range(400)}
    items = [Item("tool_result", facts[f], 1, False, (f,), "result") for f in facts]
    assert set(StandInSummariser(facts, keep=1.0)(items).facts) == set(facts)
    assert StandInSummariser(facts, keep=0.0)(items).facts == ()
    kept = len(StandInSummariser(facts, keep=0.8, seed=3)(items).facts)
    assert 0.74 * 400 < kept < 0.86 * 400


def test_compaction_never_touches_a_pinned_item_and_keeps_recent_turns():
    session = agent_session(seed=2)
    history = session.history(30)
    out = compact(history, StandInSummariser(session.facts, keep=0.5, seed=1), 6, 30)
    assert out[0] is session.rule and sum(it.kind == "summary" for it in out) == 1
    assert [it for it in history if it.turn >= 24] == [it for it in out if it.kind != "summary" and it.turn >= 24]
    again = compact(out + [session.calls[30], session.results[30]], StandInSummariser(session.facts, 0.5, 1), 6, 40)
    assert sum(it.kind == "summary" for it in again) == 1


def test_a_perfect_summariser_answers_and_truncation_does_not():
    session = agent_session(seed=1)
    compacted = run_policy(session, "compact", TOK, BUDGET, keep=1.0)
    truncated = run_policy(session, "truncate", TOK, BUDGET)
    assert all(total(TOK, items) <= BUDGET for _, items in compacted + truncated)
    assert answerable(compacted[-1][1], session.needed) and not answerable(truncated[-1][1], session.needed)
    with pytest.raises(ValueError, match="no policy"):
        run_policy(session, "forget", TOK, BUDGET)


def test_step_9_cuts_the_rule_only_under_truncation(monkeypatch):
    from lab.conversations import RULES

    def complete(model, prompts, max_new, **kw):
        """STAND-IN for ASSISTANT: follows a rule only when the rule's text is in its prompt."""
        out = []
        for ids in prompts:
            text = TOK.decode(ids)
            rule = next((r for r, (said, _) in RULES.items() if said in text), None)
            out.append((TOK.encode(RULES[rule][1]("cat") if rule else "cat"), True))
        return out

    monkeypatch.setattr("lab.assistant.assistant", lambda tier="base": (None, TOK))
    monkeypatch.setattr("lab.sft.complete", complete)
    out = io.StringIO()
    with redirect_stdout(out):
        runpy.run_path(str(HERE / "steps/s09_assistant.py"), run_name="test")
    lines = out.getvalue().splitlines()
    assert lines[0].split() == "truncate: rule in the request 0, follows it 0; rule cut 300, follows it 0".split()
    assert lines[1].split() == "pinned : rule in the request 300, follows it 300; rule cut 0, follows it 0".split()
