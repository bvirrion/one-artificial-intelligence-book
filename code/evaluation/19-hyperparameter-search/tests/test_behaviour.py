"""What ch. 19 relies on, with no long run: CI checks this. The space and the pools are fixed
by their seeds; the expected maximum is the mean at one setting and the maximum in the limit;
halving charges each setting the epochs of the last rung it reached; only the steps that
compare on test read the test images."""
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import search  # noqa: E402
from search import RUNGS, expected_max, halving, pool, sample  # noqa: E402


def test_space_and_pools():
    c = sample(random.Random(5), method=False)
    assert c["smooth"] == 0.0 and 10 ** -3.5 <= c["lr"] <= 10 ** -1.5
    assert all(0.0 <= s["smooth"] <= 0.3 for s in pool(method=True, n=20))
    assert pool(method=False, n=5) == pool(method=False)[:5] != pool(method=True)[:5]
    assert RUNGS == (1, 3, 9, 27)


def test_expected_max():
    v = [0.1, 0.2, 0.3, 0.4]
    assert abs(expected_max(v, 1) - 0.25) < 1e-12
    two = 0.1 / 16 + 0.2 * 3 / 16 + 0.3 * 5 / 16 + 0.4 * 7 / 16
    assert abs(expected_max(v, 2) - two) < 1e-12
    assert expected_max(v, 1) < expected_max(v, 4) < expected_max(v, 400) <= 0.4


def test_halving_cost(monkeypatch):
    """With fake curves, bracket 3 of Hyperband: 27 settings cost 18 + 18 + 18 + 27 = 81."""
    settings = [{"id": i} for i in range(27)]
    monkeypatch.setattr(search, "run",
                        lambda c, seed=0: {"curve": dict.fromkeys(RUNGS, c["id"])})
    best, spent = halving(settings)
    assert best == {"id": 26} and spent == 81
    _, spent = halving(settings[:12], rung=1)
    assert spent == 78


def test_only_comparisons_read_the_test_images():
    readers = {p.name for p in (HERE / "steps").glob("s[0-9]*.py")
               if re.search(r"\[['\"]test['\"]\]", p.read_text())}
    assert readers == {"s02_fair.py", "s09_selection.py", "s10_report.py"}
