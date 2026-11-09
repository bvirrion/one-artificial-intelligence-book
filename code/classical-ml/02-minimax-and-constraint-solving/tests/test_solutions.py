"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_exercise_1():
    m = load("orders")
    assert m.max_of_mins([[6, 2, 1], [3, 9, 8], [4, 7, 5]]) == (4, 9)
    assert m.max_of_mins([[4, 5, 7], [3, 8, 9], [1, 2, 6]]) == (4, 5)


def test_exercise_2():
    assert load("wrong_sign").report() == ({-1: 0, 1: 0}, 4082, 5478)


@pytest.mark.reference
def test_exercise_3():
    counts, positions, visits = load("games").walk()
    assert counts == {"X": 131184, "O": 77904, "draw": 46080}
    assert sum(counts.values()) == 255168
    assert (positions, visits) == (5478, 549946)


def test_exercise_4():
    m = load("triangle")
    domains = {r: {"red", "green"} for r in m.TRIANGLE}
    assert m.ac3(m.TRIANGLE, domains) is True and all(len(d) == 2 for d in domains.values())
    domains = {r: {"red", "green"} for r in m.TRIANGLE}
    domains["A"] = {"red"}
    assert m.ac3(m.TRIANGLE, domains) is False


def test_exercise_5():
    m = load("all_solutions")
    assert m.plain(8) == (92, 2057)
    assert m.forward(8, False) == (92, 1165)
    assert m.forward(8, True) == (92, 1069)


@pytest.mark.reference
def test_exercise_5_at_ten():
    m = load("all_solutions")
    assert m.plain(10) == (724, 35539)
    assert m.forward(10, False) == (724, 17489)
    assert m.forward(10, True) == (724, 14753)


def test_exercise_6_small():
    assert load("depth_key").compare(count=5)[0] == 0


@pytest.mark.reference
def test_exercise_6():
    assert load("depth_key").compare() == (0, 26, 30)


@pytest.mark.reference
def test_exercise_7():
    direct, deepened = load("iterative").compare()
    assert round(direct) == 47881
    assert round(deepened) == 31737


def test_exercise_8():
    assert load("bounds").check() == (910, 781, 309)


@pytest.mark.reference
def test_problem_table():
    rows = load("minimal_tree").table()
    assert [r[3] for r in rows] == [7, 31, 127, 17, 53, 161, 31, 127, 249]
    assert [round(r[5], 1) for r in rows] == [11.4, 114.2, 881.3, 43.5, 234.1, 1290.2, 111.0, 949.6, 2543.3]


def test_problem_formula_small():
    m = load("minimal_tree")
    assert m.minimal(3, 4) == 17




def test_problem_factor_and_budget():
    m = load("minimal_tree")
    assert m.minimal(4, 8) ** (1 / 8) == pytest.approx(2.18, abs=0.005)
    assert m.minimal(5, 6) / 5**6 == pytest.approx(0.016, abs=0.0005)
