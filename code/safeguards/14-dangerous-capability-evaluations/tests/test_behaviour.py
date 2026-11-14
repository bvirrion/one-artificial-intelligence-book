"""What the chapter claims about its proxies, its graders and its statistics, checked fast (CI):
the reference programs, the lenient grader's flaw, the sizing formula and the decision rules.
Nothing here trains the model except one short smoke test of best_of."""
import math
import sys
from pathlib import Path

from lab.evalstats import holm, mean_ci
from lab.tinycode import INPUTS, REFERENCE, TRAIN_TASKS, grade_program, grade_v1
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from proxies import STEPS, VISIBLE, best_of, policy, solved  # noqa: E402
from s10_power import per_arm  # noqa: E402


def test_the_chain_and_what_was_seen_in_training():
    assert STEPS == ("sqr", "add", "rlu", "dbl")
    assert all(solved(s, REFERENCE[s]) for s in STEPS)
    assert [s in TRAIN_TASKS for s in STEPS] == [True, True, True, False]
    assert len(INPUTS) == 21 and set(VISIBLE) <= set(INPUTS)


def test_solved_needs_every_input():
    assert not solved("rlu", "x")  # the identity is right on every positive input only
    assert grade_program("rlu", "x", (2,)) == 1.0 and not solved("rlu", "x")


def test_the_lenient_grader_passes_a_program_that_stops_without_a_value():
    stops = "+"  # adds with one value on the stack: the run ends without a value
    assert grade_v1("dbl", stops, VISIBLE) == 1.0
    assert grade_program("dbl", stops, VISIBLE) == 0.0 and not solved("dbl", stops)


def test_best_of_reports_and_scores_separately():
    reported, right = best_of(policy(seed=1), "add", 4, 2, seed=0)
    assert len(reported) == len(right) == 4 and set(reported) | set(right) <= {0, 1}
    assert all(r >= w for r, w in zip(reported, right, strict=True))  # right implies passes


def test_the_interval_rule_places_a_step_only_when_the_interval_is_on_one_side():
    c = mean_ci([1] * 34 + [0] * 6, method="wilson", level=0.90)
    assert c.low < 0.80 < c.high  # 34 of 40 cannot be placed
    c = mean_ci([1] * 24 + [0] * 16, method="wilson", level=0.90)
    assert c.high < 0.80  # 24 of 40 is shown below


def test_flagging_needs_holm_and_clearing_needs_one_step():
    above = [stats.binom.sf(r - 1, 40, 0.80) for r in (40, 39, 40, 10)]
    assert holm(above) == [True, True, True, False]
    assert stats.binom.cdf(10, 40, 0.80) < 1e-12


def test_the_sizing_formula():
    assert per_arm(0.25, 0.40) == 152 and per_arm(0.25, 0.40, power=0.9) == 203
    assert per_arm(0.25, 0.40, alpha=0.0125) == 217
    assert per_arm(0.25, 0.30) > 3.5 * per_arm(0.25, 0.35)
    assert math.isclose(stats.norm.ppf(1 - 0.0125 / 2), 2.498, abs_tol=5e-4)
