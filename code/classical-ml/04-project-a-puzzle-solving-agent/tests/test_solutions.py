"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_exercise_1():
    assert math.factorial(16) // 2 == pytest.approx(1.046e13, rel=1e-3)
    assert math.factorial(16) / 2 * 165 == pytest.approx(1.73e15, rel=0.01)


@pytest.mark.reference
def test_exercise_2():
    assert load("parity").compare() == (362880, 362880, 181440)


def test_exercise_3():
    m = load("jugs")
    assert len(m.breadth_first(m.Jugs(5, 3, 4))[0]) == 6
    plan, stats = m.breadth_first(m.Jugs(6, 4, 5))
    assert plan is None and stats["expanded"] == 10


def test_exercise_4():
    tree, graph, iterations = load("repeats").compare()
    assert (round(tree, 2), round(graph, 2), round(iterations, 2)) == (1752.34, 1365.58, 4.78)


@pytest.mark.reference
def test_exercise_5():
    rows, states = load("linear").compare()
    assert states == 181440
    assert rows["pairs"][:2] == (7, 0) and round(rows["pairs"][3], 2) == 687.27
    assert rows["removals"][:2] == (0, 0) and round(rows["removals"][3], 2) == 700.47


def test_exercise_5_small():
    m = load("linear")
    assert m.fewest_removals([2, 1, 0]) == 2
    assert m.fewest_removals([0, 1, 2]) == 0


@pytest.mark.reference
def test_exercise_6():
    rows = load("fewest").runs()
    assert [r[1] for r in rows] == [24, 25, 24, 24, 23, 24, 27, 24, 24, 25]
    assert sum(r[3][0] is None for r in rows) == 3


@pytest.mark.reference
def test_exercise_7():
    one, two = load("bidirectional").compare()
    assert (round(one, 2), round(two, 2)) == (129209.24, 2242.76)


def test_exercise_8():
    out = load("additive").compare()
    assert out[:5] == (3024, 3024, 0, 181440, 181440)
    assert (round(out[5], 2), round(out[6], 2)) == (1228.29, 156.45)


@pytest.mark.reference
def test_problem():
    m = load("dominance")
    rows = m.by_length()
    assert [tuple(round(x, 1) for x in r[1:]) for r in rows][-1] == (131083.3, 18143.7, 1575.7)
    assert m.dominance_share() == (181440, 181440)
    assert [r[1:] for r in m.hardest()] == [(144130, 20450), (144130, 20450)]


def test_problem_factor():
    m = load("dominance")
    assert m.effective_branching(14, 3) == pytest.approx(2, abs=1e-6)
    assert m.effective_branching(1575.7, 24) == pytest.approx(1.28, abs=0.005)
    assert 18143.7 / 1575.7 == pytest.approx(11.5, abs=0.05)
    assert (1.43**32 - 1) / 0.43 == pytest.approx(218000, rel=0.01)
    assert (1.28**32 - 1) / 0.28 == pytest.approx(9600, rel=0.02)
    assert 16 * 15 * 14 * 13 * 12 * 11 == 5765760
