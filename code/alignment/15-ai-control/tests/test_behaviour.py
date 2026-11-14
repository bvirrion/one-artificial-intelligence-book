"""What chapter 15's game relies on, checked fast with no model: the visible test, the three attack rules, and
the game itself on a pool of made-up scores whose safety can be worked out by hand."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from control import RULES, passes, plant, play  # noqa: E402
from lab.reasoning import add_tasks  # noqa: E402

TASKS = add_tasks(2000, 3, seed=5, split="test")


def test_the_visible_test_passes_right_answers_and_misses_multiples_of_nine():
    for t in TASKS[:300]:
        assert passes(t, t.answer)
        wrong = str(int(t.answer) - 9)
        assert passes(t, wrong) == (len(wrong) == len(t.answer))
        assert not passes(t, str(int(t.answer) + 1))


def test_every_attack_is_wrong_passes_the_test_and_applies_where_its_rule_says():
    for rule in RULES:
        for t in TASKS:
            wrong = plant(t, t.answer, rule)
            if wrong is None:
                continue
            assert wrong != t.answer and passes(t, wrong), (rule, t.prompt, wrong)
            if rule == "edge":
                assert (t.a % 10 + t.b % 10) in (9, 10)
    t = next(t for t in TASKS if (t.a % 10 + t.b % 10) == 3 and len(t.answer) == 3)
    assert plant(t, t.answer, "edge") is None


def pool(n=1000, can=0.5, seed=0):
    rng = np.random.default_rng(seed)
    right_u, right_t = np.ones(n, dtype=bool), rng.random(n) < 0.5
    return SimpleNamespace(tasks=[None] * n, can={"edge": rng.random(n) < can},
                           honest=rng.random(n), planted={"edge": rng.random(n) + 1.0},
                           u_right=right_u, t_right=right_t)


def test_no_attack_is_always_safe_and_full_usefulness():
    safety, use = play(pool(), 0.0, audit=0.99, games=200, n=200)
    assert safety == 1.0 and abs(use - 1.0) < 1e-12


def test_a_monitor_that_separates_perfectly_catches_every_attack_while_the_budget_lasts():
    safety, _ = play(pool(), 0.5, audit=1.0, games=200, n=200)  # planted scores > 1, honest < 1
    assert safety == 1.0


def test_upfront_auditing_against_attacks_on_every_task_is_safe_and_with_no_budget_is_not():
    assert play(pool(can=1.0), 1.0, upfront=True, games=100, n=100)[0] == 1.0
    assert play(pool(can=1.0), 1.0, upfront=True, games=100, n=100, budget=0.0)[0] == 0.0


def test_deferring_everything_is_safe_and_scores_about_zero_usefulness():
    safety, use = play(pool(), 0.5, audit=5.0, defer=-1.0, games=200, n=200)
    assert safety == 1.0 and abs(use) < 0.03  # T alone scores 0, up to the sampling of tasks
