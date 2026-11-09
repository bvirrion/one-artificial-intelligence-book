"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
import math
import runpy
from fractions import Fraction
from pathlib import Path

import pytest

CH = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth16x_{name}", CH / "exercises" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1_ex2_ex3():
    assert sum(a + b == 9 for a in range(1, 7) for b in range(1, 7)) == 4
    assert 1 - 0.5 ** 10 == pytest.approx(1023 / 1024)
    assert 0.5 * 0.4 == pytest.approx(0.2)


def test_ex5():
    m = load("how_many")
    assert round(m.needed()) == 138889
    assert round(m.needed(0.001, 0.0001)) == 99900
    assert m.measured(138889) == pytest.approx(0.00106, abs=1e-5)


def test_ex6_counts():
    total = 14 * 14
    told = total - 13 ** 2
    both = 7 * 7 - 6 * 6
    assert (told, both) == (27, 13)
    assert Fraction(both, told) == Fraction(13, 27)
    assert load("tuesday").run(1_000_000) == pytest.approx(13 / 27, abs=0.005)


def test_ex7():
    assert load("boxes").run(200_000) == pytest.approx(2 / 3, abs=0.01)


def test_ex8_formula():
    m = load("doors_n")
    for (n, k), value in (((3, 1), 2 / 3), ((4, 1), 0.375), ((10, 1), 0.1125), ((10, 8), 0.9)):
        assert m.formula(n, k) == pytest.approx(value)


@pytest.mark.reference
def test_ex8_printed(capsys):
    runpy.run_path(str(CH / "exercises" / "doors_n.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "4 doors, 1 opened: switching 0.3768" in out
    assert "10 doors, 8 opened: switching 0.9010" in out


def test_problem_formula():
    m = load("birthday_attack")
    assert math.sqrt(2 * math.log(2)) == pytest.approx(1.177, abs=1e-3)
    assert 1.1774 * math.sqrt(365) == pytest.approx(22.5, abs=0.05)
    assert m.probability(10 ** 6, 2 ** 64) == pytest.approx(2.71e-8, rel=0.01)
    assert m.probability(10 ** 10, 2 ** 64) == pytest.approx(0.933, abs=0.001)
    assert math.log2(10 ** 20 / (2 * 1e-6)) == pytest.approx(85.4, abs=0.1)
    assert 1.1774 * 2 ** 32 == pytest.approx(5.06e9, rel=0.01)


@pytest.mark.reference
def test_problem_printed(capsys):
    runpy.run_path(str(CH / "exercises" / "birthday_attack.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "2^16   2000            301              1.176            1.250" in out
    assert "2^32    100          78178              1.193            1.213" in out
    assert "median over 40 runs: 84357.0" in out
