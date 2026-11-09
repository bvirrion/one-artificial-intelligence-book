"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
spec = importlib.util.spec_from_file_location("g", STEPS / "s04_graph.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def L(w, b, x1=1.0, y1=2.0, x2=3.0, y2=3.0):
    return (w * x1 + b - y1) ** 2 + (w * x2 + b - y2) ** 2


def slope(f, a, h=1e-6):
    return (f(a + h) - f(a - h)) / (2 * h)


def test_exercises():
    assert g.evaluate(g.GRAPH, {"w": 3.0, "b": 1.0, "x": 3.0, "y": 1.0})["e"] == 9.0
    assert round(slope(lambda w: (w * 3 + 1 - 1) ** 2, 3.0)) == 54
    assert round(slope(lambda b: (3 * 3 + b - 1) ** 2, 1.0)) == 18
    assert round(slope(lambda w: (w + 1) * (3 - w), 2.0)) == -2
    assert round(2 * math.exp(1), 2) == 5.44 and round(math.exp(1), 2) == 2.72


def test_half_gradient_is_learning_rate_005():
    w1, b1, w2, b2 = 3.0, 1.0, 3.0, 1.0
    for _ in range(40):
        e1, e2 = 2 * w1 + b1 - 1, 2 * w2 + b2 - 1
        w1, b1 = w1 - 0.1 * (0.5 * 2 * e1 * 2), b1 - 0.1 * (0.5 * 2 * e1)
        w2, b2 = w2 - 0.05 * (2 * e2 * 2), b2 - 0.05 * (2 * e2)
        assert (w1, b1) == (w2, b2)


def test_weekend_problem():
    assert L(1.0, 0.0) == 1.0
    assert round(slope(lambda w: L(w, 0.0), 1.0), 6) == -2.0
    assert round(slope(lambda b: L(1.0, b), 0.0), 6) == -2.0
    assert round(L(1.1, 0.1), 6) == 0.8
    assert round(L(1.2, 0.2), 6) == 1.0
    assert 5 * 2 - 1 == 9


def test_problem_question_12_the_overwriting_bug():
    """Point 1's nodes first in the table, so its contributions overwrite point 2's in the backward sweep."""
    bar = {}
    w, b = 1.0, 0.0
    e1, e2 = w * 1 + b - 2, w * 3 + b - 3
    bar["e2"] = e2
    bar["b"] = bar["e2"]
    bar["w"] = 3 * bar["e2"]
    bar["e1"] = e1
    bar["b"] = bar["e1"]
    bar["w"] = 1 * bar["e1"]
    assert (bar["w"], bar["b"]) == (-1.0, -1.0)


def test_problem_question_12_at_the_origin():
    e1, e2 = 0 * 1 + 0 - 2, 0 * 3 + 0 - 3
    assert (e1, e2) == (-2, -3)
    assert (2 * e1 * 1 + 2 * e2 * 3, 2 * e1 + 2 * e2) == (-22, -10)
    assert (e1 * 1, e1) == (-2, -2)
