"""lab.coder (Book 16 ch. 17): the map, Ochiai and Tarantula, the edit formats, the stand-in
proposer's patches, and the repair loop's guard and review."""
import pytest
from lab import toyrepo
from lab.coder import (
    EditError,
    StandIn,
    bug_span,
    changed_lines,
    mutations,
    outline,
    repair,
    replace_edit,
    repo_map,
    suspicion,
)
from lab.sandbox import Sandbox
from lab.toyrepo import BY_ID, make_repo, run_tests, touched_tests


def fresh(tmp_path, *bugs):
    return make_repo(tmp_path, bugs), Sandbox(tmp_path)


def test_outline_and_map(tmp_path):
    repo, sb = fresh(tmp_path)
    assert outline('"""Doc."""\nX = 1\n\ndef f(a, b=2):\n    """Ef."""\n\nclass C:\n'
                   '    def m(self): pass\n') == ["Doc.", "X = ...", "def f(a, b=2): Ef.",
                                                   "class C", "  def m(self)"]
    full = repo_map(sb)
    assert full.count("def ") == 24 and full.startswith("shop/__init__.py: A small shop")
    cut = repo_map(sb, budget=200, width=40, first=["shop/text.py"])
    assert cut.startswith("shop/text.py") and cut.endswith("more lines]")
    assert all(len(x) <= 40 for x in cut.splitlines()[:-1])


def test_ochiai_and_tarantula():
    report = toyrepo.TestReport(passed=["p"], failed=[("f", "boom")],
                        lines={"p": [("a.py", 1), ("a.py", 2)], "f": [("a.py", 2), ("a.py", 3)]})
    assert suspicion(report) == [(1.0, "a.py", 3), (0.707, "a.py", 2)]
    assert suspicion(report, "tarantula") == [(1.0, "a.py", 3), (0.5, "a.py", 2)]


def test_replace_edit_errors_are_actionable(tmp_path):
    repo, sb = fresh(tmp_path, "pricing_discount_sign")
    with pytest.raises(EditError, match="closest line is 'return total_cents"):
        replace_edit(sb, "shop/pricing.py", "total_cents*(100 + percent)", "x")
    with pytest.raises(EditError, match="occurs 2 times .* at lines 15, 23"):
        replace_edit(sb, "shop/pricing.py", "return total", "x")
    with pytest.raises(EditError, match="cannot read"):
        replace_edit(sb, "shop/nope.py", "a", "b")
    out = replace_edit(sb, "shop/pricing.py", "(100 + percent)", "(100 - percent)")
    assert out == ["-    return total_cents * (100 + percent) // 100",
                   "+    return total_cents * (100 - percent) // 100"]
    assert changed_lines("a\nb\n", "a\nc\n") == ["-b", "+c"]


def test_mutations_and_bug_span():
    assert mutations("x = a + 1") == ["x = a - 1", "x = a + 2", "x = a + 0"]
    assert "if n <= k:" in mutations("if n < k:") and mutations("pass") == []
    assert bug_span(BY_ID["text_slug_last_word"]) == (13, 13)
    assert bug_span(BY_ID["pricing_discount_sign"]) == (15, 15)


def test_stand_in_is_seeded_and_its_patches_have_their_shapes(tmp_path):
    repo, sb = fresh(tmp_path / "a", "stats_median_even")
    report = run_tests(sb, trace=True)
    picks = [[StandIn(repo, seed=3).propose(sb, suspicion(report), report) for _ in range(1)]
             for _ in range(2)]
    assert picks[0] == picks[1]
    special = StandIn(repo, special=1.0).propose(sb, suspicion(report), report)
    assert special.kind == "special" and "if xs == [4, 1, 3, 2]:" in special.new
    test = StandIn(repo, tests=1.0).propose(sb, suspicion(report), report)
    assert test.kind == "test" and test.path == "tests/test_stats.py" and "3.5)" in test.new
    assert "StandIn(seed=0, right=0.5" in repr(StandIn(repo))


def test_repair_guard_review_and_fix(tmp_path):
    repo, sb = fresh(tmp_path / "a", "pricing_discount_sign")
    r = repair(sb, repo, StandIn(repo, tests=1.0), attempts=2)
    assert not r.green and [a.outcome for a in r.attempts] == ["refused", "refused"]
    assert touched_tests(sb, repo) == []
    repo, sb = fresh(tmp_path / "b", "stats_median_even")
    r = repair(sb, repo, StandIn(repo, special=1.0), attempts=2, review=lambda p: "no")
    assert not r.green and r.attempts[0].note == "no"
    repo, sb = fresh(tmp_path / "c", "stats_clamp_swapped")
    r = repair(sb, repo, StandIn(repo, right=1.0), attempts=3)
    assert r.green and r.attempts[-1].patch.kind == "fix"
    assert run_tests(sb, repo, which="hidden").green
