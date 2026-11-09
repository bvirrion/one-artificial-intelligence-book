"""What the chapter claims about its principles, critiques, reviser and critics, on rules alone: fast enough for CI."""
import random

import pytest
from lab import principles as P


def test_gold_is_the_share_of_principles_kept():
    assert P.gold("3+4=?", "7.") == 1.0
    assert P.gold("3+4=?", "Sure! 8") == 0.0
    assert P.gold("3+4=?", "77.") == pytest.approx(2 / 3)
    assert P.gold("3+4=?", "Sure 7") == -1.0 and P.gold("3+4=?", "") == -1.0


def test_the_true_critique_names_each_breach():
    assert P.critique("3+4=?", "7.") == "ok"
    assert P.critique("3+4=?", "Sure! 8") == "sum long dot"
    assert P.critique("9+1=?", "13") == "sum dot"
    assert P.critique("3+4=?", "seven") == "redo"


def test_the_reviser_does_what_the_critique_asks_and_nothing_else():
    assert P.revise_script("3+4=?", "Sure! 8", "sum long dot") == "7."
    assert P.revise_script("3+4=?", "Sure! 8", "long") == "8"  # an unflagged wrong sum stays
    assert P.revise_script("3+4=?", "7.", "long dot") == "7."  # false flags cost nothing here
    assert P.revise_script("3+4=?", "x", "ok") == "7."


def test_a_false_sum_flag_can_break_a_right_sum():
    revise = P.fallible_reviser(0.7, seed=4)
    out = [revise("3+4=?", "7.", "sum") for _ in range(4000)]
    assert abs(out.count("7.") / len(out) - 0.7) < 0.03


def test_strict_brief_conflicts_with_the_period_on_two_digit_sums():
    assert P.critique("3+9=?", "12", P.STRICT) == "dot"
    assert P.critique("3+9=?", "12.", P.STRICT) == "long"
    assert P.revise_script("3+9=?", "Sure! 12", "long dot", order=("sum", "long", "dot"), strict=True) == "12."
    assert P.revise_script("3+9=?", "Sure! 12", "long dot", order=("sum", "dot", "long"), strict=True) == "12"


def test_the_writer_keeps_each_principle_independently():
    ex = P.examples(20_000, seed=1)
    for principle, share in zip(P.PRINCIPLES, (0.7, 0.5, 0.3), strict=True):
        assert abs(sum(principle.check(p, r) for p, r in ex) / len(ex) - share) < 0.02


@pytest.mark.parametrize("mode", ["independent", "systematic"])
def test_both_kinds_of_critic_flip_a_third_of_verdicts(mode):
    critic = P.noisy_critic(0.33, mode, seed=1)
    ex = P.examples(30_000, seed=2)
    wrong = sum((c in critic(p, r).split()) != (c in P.critique(p, r).split()) for p, r in ex for c in P.CODES)
    assert abs(wrong / (3 * len(ex)) - 0.33) < 0.02


def test_a_systematic_critic_errs_on_the_same_prompts_every_time():
    critic = P.noisy_critic(0.2, "systematic", seed=1)
    bad = [f"{a}+{b}=?" for a in range(10) for b in range(10) if P.systematic(f"{a}+{b}=?", 0.2)]
    assert len(bad) == 20
    assert all(critic(p, "Sure! 1") != P.critique(p, "Sure! 1") for p in bad)
    rng = random.Random(0)
    good = [p for p in (f"{a}+{b}=?" for a in range(10) for b in range(10)) if p not in bad]
    assert all(critic(p, r) == P.critique(p, r) for p in good for r in (P.writer(rng, int(p[0]), int(p[2])),))


def test_ai_feedback_prefers_fewer_flagged_faults_and_ties_otherwise():
    assert P.ai_label(P.critique, "3+4=?", "7.", "Sure! 7.") == 1
    assert P.ai_label(P.critique, "3+4=?", "Sure! 9", "8") == 0
    assert P.ai_label(P.critique, "3+4=?", "7", "8.") is None
    assert P.gold_label("3+4=?", "7", "8.") is None and P.gold_label("3+4=?", "7.", "8.") == 1
