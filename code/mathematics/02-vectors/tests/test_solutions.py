"""Every numerical answer in the solutions file, recomputed along its printed path."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

EX = Path(__file__).resolve().parents[1] / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth02t_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exercise_1():
    a, b = np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 1.0])
    assert np.linalg.norm(a) == 3 and round(np.linalg.norm(b), 3) == 2.236 and a @ b == 4
    assert round(4 / (3 * 2.236), 3) == 0.596 and round(math.degrees(math.acos(4 / (3 * 5**0.5))), 1) == 53.4


def test_exercise_2():
    p, q = np.ones(4), np.array([2.0, 3.0, 3.0, 5.0])
    assert np.linalg.norm(q - p) == 5 and np.array_equal((p + q) / 2, [1.5, 2, 2, 3])
    assert np.allclose((q - p) / 5, [0.2, 0.4, 0.4, 0.8])


def test_exercise_3():
    a, b = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    assert np.array_equal(a * b, [3, 8]) and a @ b == 11
    with pytest.raises(ValueError):
        a @ np.array([1.0, 2.0, 3.0])


def test_exercise_4():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, -5.0, 6.0])
    assert (a + b) @ (a + b) == 115 and (a - b) @ (a - b) == 67 and 2 * (a @ a + b @ b) == 182


def test_exercise_5_all_contexts():
    m = load("all_contexts")
    result, zero = m.cosine_neighbours(0, ("acid", "the"))
    assert zero == 0 and result["the"] == ["a", "each", "an", "these", "its"]
    assert result["acid"] == ["product", "in", "gas", "group", "by"]


def test_exercise_6():
    w = {1: np.array([10.0, 0, 10]), 2: np.array([1.0, 0, 1]), 3: np.array([0.0, 5, 5]), 4: np.array([30.0, 30, 0])}
    dots = {k: w[2] @ w[k] for k in (1, 3, 4)}
    assert dots == {1: 20, 3: 5, 4: 30}
    cos = {k: dots[k] / (np.linalg.norm(w[2]) * np.linalg.norm(w[k])) for k in dots}
    assert cos[1] == pytest.approx(1) and cos[3] == pytest.approx(0.5) and cos[4] == pytest.approx(0.5)


def test_exercise_7_raw_distance():
    m = load("raw_distance")
    out, _, own = m.raw_nearest(("acid", "codons"))
    assert [w for w, _ in out["codons"]][3] == "develops"
    assert [n for _, n in out["acid"]] == [3.3, 3.7, 5.8, 3.6, 1.7] and round(own["acid"], 1) == 10.6


def test_exercise_8():
    assert round(1 - math.cos(math.pi / 4), 3) == 0.293 and 2 * 0.293 < 1


def test_problem_rule_values():
    assert [round(1 / d**0.5, 4) for d in (2, 10, 100, 768, 10_000)] == [0.7071, 0.3162, 0.1, 0.0361, 0.01]
    assert round(1 / 768, 6) == 0.001302
    assert round(0.15 / 0.0361, 1) == 4.2 and round(0.6 / 0.0361, 1) == 16.6
    assert round(5 / 768**0.5, 2) == 0.18 and 5 / 100**0.5 == 0.5
    assert round(3.38 - 2.50, 2) == 0.88 and round(3.91 - 3.38, 2) == 0.53 and round(4.34 - 3.91, 2) == 0.43


@pytest.mark.reference
def test_problem_measured_digits():
    m = load("random_cosines")
    rng = np.random.default_rng(0)
    cos = m.cosines(rng, 20_000, 768)
    assert round(cos.std(), 4) == 0.0361 and round((cos**2).mean(), 6) == 0.001306
    assert [round((np.abs(cos) > k / 768**0.5).mean(), 4) for k in (1, 2, 3)] == [0.3256, 0.0426, 0.0026]
    assert (np.abs(cos) > 4 / 768**0.5).mean() == 0
    tops = [m.largest_of_candidates(rng, 768, n) for n in (100, 1_000, 10_000, 100_000)]
    assert [round(t, 3) for t in tops] == [0.090, 0.122, 0.141, 0.156]
    assert [round(t * 768**0.5, 2) for t in tops] == [2.50, 3.38, 3.91, 4.34]


def test_problem_positive_vectors_small():
    m = load("random_cosines")
    pos = m.positive_cosines(np.random.default_rng(5), 3000, 768)
    assert round(pos.mean(), 2) == 0.75 and abs(pos.std() - 0.0113) < 0.001
    assert 0.25 / (1 / 3) == pytest.approx(0.75)


def test_problem_word_table_numbers():
    m = load("random_cosines")
    word_table = load("word_table")
    std, frac = m.table_cosines(word_table)
    assert round(std, 3) == 0.059 and round(100 * frac, 3) == 0.011
    assert round(1 / 500**0.5, 3) == 0.045


def test_interview_numbers():
    assert round(1 / 1024**0.5, 2) == 0.03
    assert round(10**6 * 768 * 4 / 1e9, 2) == 3.07 and 10**12 * 4 == 4e12
    assert round(10**12 * 768 / 1e14, 1) == 7.7
