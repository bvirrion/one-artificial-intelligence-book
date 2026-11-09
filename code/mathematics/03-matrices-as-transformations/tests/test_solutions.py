"""Every number in the solutions, recomputed along the printed path."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth03_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ex1():
    M = np.array([[1, 2], [3, 4]])
    assert (M @ [1, -1]).tolist() == [-1, -1]


def test_ex2():
    assert np.linalg.det(np.array([[0, 1], [1, 0]])) == pytest.approx(-1)
    assert np.linalg.det(np.array([[0, -1], [1, 0]])) == pytest.approx(1)
    assert np.linalg.det(np.array([[1, 0], [0, 0]])) == 0


def test_ex3():
    M = np.array([[3.0, 1.0], [1.0, 2.0]])
    assert np.linalg.det(M) == pytest.approx(5)
    assert np.allclose(np.linalg.inv(M), np.array([[2, -1], [-1, 3]]) / 5)
    assert (M @ [1, 1]).tolist() == [4, 3]


def test_ex4_adjoint_identity():
    rng = np.random.default_rng(0)
    M, v, w = rng.normal(size=(2, 2)), rng.normal(size=2), rng.normal(size=2)
    assert (M @ v) @ w == pytest.approx(v @ (M.T @ w))


def test_ex5(capsys):
    load("twelve_turns")
    out = capsys.readouterr().out.split("\n")
    a, b = float(out[0].split()[-1]), float(out[1].split()[-1])
    assert 6e-15 < a < 8e-15
    assert 5e-12 < b < 7e-12
    assert 800 < b / a < 1200


def test_ex6():
    m = load("about_a_point")
    assert m.about_c(np.zeros(2)).tolist() == [8, 2]
    assert m.about_c(m.c).tolist() == [3, 5]
    assert m.about_c(np.array([1.0, 0.0])).tolist() == [8, 3]
    assert (m.about_c(m.a + m.b)).tolist() == [7, 3]
    assert (m.about_c(m.a) + m.about_c(m.b)).tolist() == [15, 5]


def test_ex7_reflection_form():
    t = 0.7
    u = np.array([np.cos(t), np.sin(t)])
    w = -np.array([-np.sin(t), np.cos(t)])
    M = np.column_stack([u, w])
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    assert np.allclose(M, R @ np.diag([1.0, -1.0]))
    assert np.linalg.det(M) == pytest.approx(-1)


@pytest.mark.reference
def test_ex8_digits(capsys):
    load("roundtrip")
    out = capsys.readouterr().out
    assert "central pixels: 1528" in out
    assert "nearest   round trip: error 5.196, pixels returned exactly 0.849; against truth: 3.719" in out
    assert "bilinear  round trip: error 13.288, pixels returned exactly 0.000; against truth: 0.355" in out


def test_problem_recipe_and_q4():
    m = load("two_points")
    A = m.from_two_points(np.array([1.0, 0.0]), np.array([0.0, 5.0]), np.array([0.8, 0.6]), np.array([-3.0, 4.0]))
    assert np.allclose(A, m.TRUE)
    assert np.abs(m.from_two_points(m.F[1], m.F[9], m.TRUE @ m.F[1], m.TRUE @ m.F[9]) - m.TRUE).max() < 1e-15


def test_problem_q8_frobenius_is_exact():
    for phi in np.radians([90, 37, 5, 0.3]):
        P = np.array([[1, np.cos(phi)], [0, np.sin(phi)]])
        assert np.linalg.norm(np.linalg.inv(P)) == pytest.approx(np.sqrt(2) / np.sin(phi))


@pytest.mark.parametrize("deg,value", [(90, 0.0199), (60, 0.0229), (30, 0.0396), (10, 0.1139), (3, 0.3778), (1, 1.1329), (0.1, 11.3284)])
def test_problem_measured(deg, value):
    m = load("two_points")
    assert m.measured(deg, trials=4000) == pytest.approx(value, abs=6e-5)


def test_problem_mutant_ignoring_the_inverse_misses_the_law():
    m = load("two_points")
    predicted = 2 * 0.01 / np.sin(np.radians(3))
    assert m.measured(3, trials=500) == pytest.approx(predicted, rel=0.1)
    wrong = 0.01 / np.sin(np.radians(3))
    assert m.measured(3, trials=500) != pytest.approx(wrong, rel=0.1)


def test_problem_pairs_of_corners():
    m = load("two_points")
    sizes = {}
    for i in range(1, 10):
        for j in range(i + 1, 10):
            P = np.column_stack([m.F[i], m.F[j]])
            if abs(np.linalg.det(P)) > 1e-9:
                sizes[(i, j)] = np.linalg.norm(np.linalg.inv(P))
    best = min(sizes, key=sizes.get)
    worst = max(sizes, key=sizes.get)
    assert m.F[best[0]].tolist() == [3, 4] and m.F[best[1]].tolist() == [0, 5]
    assert sizes[best] == pytest.approx(0.4714, abs=1e-4)
    assert m.F[worst[0]].tolist() == [2, 3] and m.F[worst[1]].tolist() == [3, 5]
    assert sizes[worst] == pytest.approx(6.8557, abs=1e-4)
    a, b = m.F[worst[0]], m.F[worst[1]]
    assert np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))) == pytest.approx(2.73, abs=0.01)
    assert np.sqrt(2) / 0.6 == pytest.approx(2.357, abs=1e-3)
    assert np.sqrt(2) / 0.6 / 5 == pytest.approx(0.4714, abs=1e-4)


def test_holes_percentage_in_interview():
    assert 472 / (472 + 3008) == pytest.approx(0.136, abs=0.001)
