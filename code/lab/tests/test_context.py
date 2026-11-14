"""lab/context.py (Book 16 ch. 3): the builder, the pins, the drop order, clearing, compaction and the generated
sessions. Fast: the corpus loads once."""
from lab.chat import load_tokenizer
from lab.context import (
    POLICIES,
    Item,
    Section,
    StandInSummariser,
    agent_session,
    build_context,
    clear_results,
    compact,
    cost,
    kept_items,
    run_policy,
    total,
    truncate_front,
)

TOK = load_tokenizer()


def items(n, turn0=1):
    out = []
    for t in range(turn0, turn0 + n):
        out += [Item("tool_call", f"read_doc(part={t})", t, False, (), "call"),
                Item("tool_result", "word " * 40, t, False, (f"F{t}",), "result")]
    return out


def test_cost_and_total_count_role_and_end_tokens():
    it = Item("user", "hello there")
    assert cost(TOK, it) == len(TOK.encode("hello there")) + 2 and total(TOK, [it]) == cost(TOK, it) + 2


def test_build_context_fits_keeps_order_and_drops_lowest_priority_first():
    rule = Item("user", "Never open drafts.", 0, True, ("R",), "rule")
    sections = [Section("system", [Item("system", "You are an agent.", 0, True)], priority=9),
                Section("notes", [Item("system", "note " * 30, 0)], budget=50, priority=2),
                Section("history", [rule] + items(10), priority=0)]
    messages, report = build_context(sections, 300, TOK)
    kept = kept_items(sections, 300, TOK)
    assert report.fits and report.total <= 300 and [it.message() for it in kept] == messages
    assert rule in kept and kept[0].text == "You are an agent."
    assert report.dropped[0].text.startswith("note")  # cut to its own budget first
    assert all(it.kind in ("call", "result") for it in report.dropped[1:])  # then history, not system
    assert {it.turn for it in kept if it.kind == "call"} == {it.turn for it in kept if it.kind == "result"}
    assert report.tokens["notes"] == 0  # the note alone is over its own budget of 50


def test_truncate_front_drops_pinned_items_too():
    rule = Item("user", "Never open drafts.", 0, True, ("R",), "rule")
    kept = truncate_front([rule] + items(10), 200, TOK)
    assert rule not in kept and sum(cost(TOK, it) for it in kept) <= 200


def test_clear_results_and_compact():
    hist = [Item("user", "task", 0, True, ("R",), "rule")] + items(10)
    cleared = clear_results(hist, 3, 11)
    assert [it.kind for it in cleared if it.turn < 8 and it.role == "tool_result"] == ["stub"] * 7
    facts = {f"F{t}": f"fact {t}" for t in range(1, 11)}
    out = compact(hist, StandInSummariser(facts, keep=1.0), 3, 11)
    summary = [it for it in out if it.kind == "summary"]
    assert out[0] is hist[0] and len(summary) == 1 and set(summary[0].facts) == {f"F{t}" for t in range(1, 8)}
    assert compact(out, StandInSummariser(facts, keep=1.0), 3, 5) == out  # nothing older to compact


def test_sessions_are_seeded_and_policies_fit():
    a, b = agent_session(seed=4, turns=20), agent_session(seed=4, turns=20)
    assert a.results[5].text == b.results[5].text and a.trap == b.trap and len(a.facts) == 9
    for policy in POLICIES:
        for _, seen in run_policy(a, policy, TOK, 3000):
            assert total(TOK, seen) <= 3000
