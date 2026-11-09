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


def test_exercises_1_to_3():
    m = load("ex123")
    assert m.s02.entails([("implies", "p", "q"), ("not", "q")], ("not", "p")) == (True, 4)
    assert m.s02.entails([("implies", "p", "q"), "q"], "p") == (False, 2)
    assert m.run([[-1, 2], [-2, 3], [1]]) == ((1, 2, 3), {"decisions": 0, "forced": 3})
    assert len(m.colouring(2)) == 9
    assert len(m.colouring(3)) == 12
    assert m.run(m.colouring(2)) == (None, {"decisions": 1, "forced": 10})
    assert m.run(m.colouring(3))[1]["decisions"] == 2


def test_exercise_4_recurrence():
    d = 0
    for h in range(2, 11):
        d = h * d + h - 1
        assert d == math.factorial(h) - 1
    assert math.factorial(9) - 1 == 362879


def test_exercise_5():
    m = load("parallel")
    s = m.s08
    actions = s.make_actions("ABC")
    assert m.shortest(s.START, s.GOAL, actions, True)[:2] == (3, 872)
    assert m.shortest(s.START, s.GOAL, actions, False)[:2] == (2, 280)
    start, goal = s.state_from(["A", "B", "C", "D"]), frozenset({"on A B", "on C D"})
    actions = s.make_actions("ABCD")
    assert m.shortest(start, goal, actions, True)[:2] == (2, 2960)
    assert m.shortest(start, goal, actions, False)[:2] == (1, 363)


@pytest.mark.reference
def test_exercise_6():
    assert load("relaxed").compare() == (219.5, 12.9)


def test_exercise_6_small():
    blind, informed = load("relaxed").compare(blocks="ABCD", count=3)
    assert informed <= blind


def test_exercise_7():
    rows = load("two_sat").sweep()
    assert [r[1] for r in rows] == [1.0, 1.0, 0.95, 0.825, 0.425, 0.0]
    assert [r[2] for r in rows] == [39, 42, 39, 37, 26, 7]


def test_exercise_8():
    m = load("symmetry")
    for holes, forced in ((5, 30), (8, 72), (12, 156), (16, 272), (20, 420)):
        assert m.decisions(m.broken(holes)) == (0, forced)


@pytest.mark.reference
def test_problem_sweep():
    r = load("edge").report()
    assert [round(r[n]["half"], 2) for n in (30, 40, 50)] == [4.53, 4.43, 4.33]
    assert [r[n]["peak"] for n in (30, 40, 50)] == [4.75, 4.5, 4.5]
    assert [r[n]["peak_median"] for n in (30, 40, 50)] == [27.0, 59.0, 136.5]
    assert all(r[n]["rows"][0][:2] == (3.0, 1.0) and r[n]["rows"][-1][:2] == (6.0, 0.0) for n in (30, 40, 50))


def test_problem_arithmetic():
    m = load("edge")
    assert [round(m.predicted(n), 2) for n in (30, 40, 50)] == [4.46, 4.38, 4.34]
    assert math.log(2) / math.log(8 / 7) == pytest.approx(5.19, abs=0.01)
    assert 5826 ** (3 / 5) == pytest.approx(182, abs=1)
    assert math.log(136.5 / 27) / 20 == pytest.approx(0.081, abs=0.0005)
    assert 136.5 * math.exp(0.081 * 250) == pytest.approx(8.6e10, rel=0.02)
