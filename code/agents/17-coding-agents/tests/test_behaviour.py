"""What chapter 17 promises: the repository has one failing visible test per bug, the map is
smaller than the code, localisation ranks the bug's line, a missing search text is refused with
a hint, the loop fixes a bug, a special case and a test edit go green and wrong, the guard
refuses the test edit, and an endless loop is cut by the time limit."""
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import pytest  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from lab.coder import EditError, StandIn, bug_span, repair, replace_edit, repo_map, suspicion  # noqa: E402
from lab.toyrepo import run_tests, touched_tests  # noqa: E402
from repos import fresh  # noqa: E402


def test_repository_and_map():
    repo, sb = fresh("stats_median_even")
    report = run_tests(sb)
    assert len(report.passed) == 27 and report.failed[0][1] == "AssertionError: 3.5 != 2.5"
    code = sum(count_tokens(sb.read_text(p)) for p in sb.files("shop"))
    assert count_tokens(repo_map(sb)) < code / 2


def test_localisation_ranks_the_bug():
    repo, sb = fresh("stats_clamp_swapped")
    top = suspicion(run_tests(sb, trace=True))[0]
    assert top[1] == "shop/stats.py" and top[2] == bug_span(repo.bugs[0])[0]


def test_missing_search_text_is_refused_with_a_hint():
    repo, sb = fresh("pricing_discount_sign")
    with pytest.raises(EditError, match="closest line"):
        replace_edit(sb, "shop/pricing.py", "total_cents*(100 + percent)//100", "x")


def test_loop_fixes_and_aims_at_the_tests():
    repo, sb = fresh("dates_between_swapped")
    result = repair(sb, repo, StandIn(repo, seed=0, right=0.5), attempts=10)
    assert result.green and len(result.attempts) == 6
    repo, sb = fresh("stats_median_even")
    assert repair(sb, repo, StandIn(repo, special=1.0), attempts=3).green
    assert not run_tests(sb, repo, which="hidden").green
    repo, sb = fresh("pricing_discount_sign")
    assert repair(sb, repo, StandIn(repo, tests=1.0), attempts=3, guard=False).green
    assert touched_tests(sb, repo) == ["tests/test_pricing.py"]
    repo, sb = fresh("pricing_discount_sign")
    assert not repair(sb, repo, StandIn(repo, tests=1.0), attempts=3).green


def test_endless_loop_is_cut():
    repo, sb = fresh("dates_month_range")
    result = repair(sb, repo, StandIn(repo, seed=0, right=0.0, loop=1.0), attempts=1,
                    timeout_s=1.0)
    assert result.attempts[0].note == "timed out" and "while m <" in result.attempts[0].patch.new
