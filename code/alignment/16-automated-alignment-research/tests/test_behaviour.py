"""What chapter 16 relies on, checked fast on made-up token streams, with no model: the three kinds
of rule, the explainer recovering a rule it can express and not one it cannot, the score on the
sample and on every position, the planted features, and the agent's cache key."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from explain import contexts, correlation, explain, match, score  # noqa: E402
from planted import activation, rules  # noqa: E402

RNG = np.random.default_rng(0)
CUR = RNG.integers(0, 40, 20_000)
PREV = np.concatenate([[-1], CUR[:-1]])


def test_the_three_kinds_of_rule():
    assert (match(("token", frozenset([3, 5])), CUR, PREV) == np.isin(CUR, [3, 5])).all()
    assert (match(("after", frozenset([7])), CUR, PREV) == (PREV == 7)).all()
    pair = match(("pair", frozenset([(7, 3)])), CUR, PREV)
    assert (pair == ((PREV == 7) & (CUR == 3))).all() and 0 < pair.sum() < (CUR == 3).sum()


def test_correlation_is_zero_for_a_constant_and_one_for_itself():
    assert correlation(np.zeros(10), np.arange(10)) == 0.0
    assert abs(correlation(np.arange(10), np.arange(10)) - 1) < 1e-12


def test_contexts_are_the_top_firing_positions_then_the_random_ones():
    a = np.zeros(1000)
    a[[5, 50, 500]] = [3.0, 2.0, 1.0]
    seen = contexts(a, top=50, random=10, seed=0)
    assert list(seen[:3]) == [5, 50, 500] and len(seen) == 13


def test_the_explainer_recovers_a_one_token_rule_and_its_score_is_high_everywhere():
    rule = ("token", frozenset([3, 5]))
    a = match(rule, CUR, PREV) * (0.5 + RNG.random(len(CUR)))
    got, own = explain(a, CUR, PREV)
    assert got == rule and own > 0.9
    assert score(got, a, CUR, PREV, "all") > 0.9


def test_a_two_token_rule_needs_the_pair_kind_and_many_random_positions():
    rule = ("pair", frozenset([(7, 3)]))
    a = match(rule, CUR, PREV) * (0.5 + RNG.random(len(CUR)))
    narrow, _ = explain(a, CUR, PREV)
    assert narrow != rule and score(narrow, a, CUR, PREV, "all") < 0.5
    wide, _ = explain(a, CUR, PREV, ("token", "after", "pair"), 2000)
    assert wide == rule and score(wide, a, CUR, PREV, "all") > 0.9


def test_the_planted_features_twelve_one_token_and_eight_two_token():
    zipf = 1 / np.arange(1, 401)
    cur = np.random.default_rng(1).choice(400, 50_000, p=zipf / zipf.sum())
    codes = SimpleNamespace(cur=cur, prev=np.concatenate([[-1], cur[:-1]]))
    planted = rules(codes)
    assert [k for k, _ in planted] == ["token"] * 8 + ["after"] * 4 + ["pair"] * 8
    assert planted == rules(codes)  # deterministic
    a = activation(planted[0], codes, 0)
    on = match(planted[0], codes.cur, codes.prev)
    assert (a[~on] == 0).all() and a[on].min() >= 0.5 and a[on].max() < 1.5


def test_the_agent_cache_key_follows_the_audit_code_not_the_docstring():
    import auditor_agent as agent

    assert agent._stem(21, 1.0) == agent._stem(21, 1.0) != agent._stem(21, 0.5)
    assert agent._stem(21, 1.0).startswith("aln16-audit-21-1.0-")
    assert list(agent.BLIND) == list(range(21, 38))
