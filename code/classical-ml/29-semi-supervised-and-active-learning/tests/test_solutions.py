"""Every numerical answer in the solutions file, recomputed. The network sweep is `reference`: its digits depend
on the processor's floating-point order."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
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


def test_uncertainty_by_hand():
    u = load("uncertainty_by_hand")
    assert u.scores([0.5, 0.3, 0.2]) == (0.5, 0.2, 1.03) and u.scores([0.45, 0.45, 0.1]) == (0.55, 0.0, 0.949)


def test_validation_size():
    v = load("validation_size")
    assert (round(v.margin(10), 3), round(v.margin(200), 3), v.rows(0.05), v.rows(0.02)) == (0.429, 0.096, 738, 4612)


def test_path_graph():
    p = load("path_graph")
    W = p.path()
    assert p.harmonic(W, [0, 4], [0, 1]) == [0.25, 0.5, 0.75]
    W[1, 4] = W[4, 1] = 1
    assert np.allclose(p.harmonic(W, [0, 4], [0, 1]), [4 / 7, 5 / 7, 6 / 7], atol=1e-4)


def test_balanced_self_training():
    assert load("balanced_self_training").compare() == {"none": 0.757, "plain": 0.657, "balanced": 0.775}


@pytest.mark.reference
def test_consistency_weight():
    assert load("consistency_weight").sweep() == {0: 0.754, 0.3: 0.774, 1: 0.788, 3: 0.782, 10: 0.708}


def test_class_mismatch():
    c = load("class_mismatch")
    assert c.baseline() == 0.824 and [c.run(s) for s in (0.0, 0.25, 0.5, 0.75)] == [0.849, 0.85, 0.829, 0.803]


def test_binary_equivalence():
    b = load("binary_equivalence")
    assert b.agreement() == (0, 9) and b.binary_check()


def test_audit():
    assert load("audit").audit() == {"audit": 0.968, "test": 0.954, "largest_gap": 0.031, "hoeffding": 0.136}


def test_weekend():
    r = load("weekend").solve()
    assert (r[0.85]["random"], r[0.85]["margin"], r[0.9]["random"], r[0.9]["margin"]) == (60, 40, 105, 70)
    assert (r[0.93]["random"], r[0.93]["margin"]) == (155, 92.5)
    assert (r[0.9]["ratio_median"], r[0.9]["ratio_q1"], r[0.9]["ratio_q3"]) == (1.53, 1.05, 1.95)
    assert (r[0.85]["ratio_median"], r[0.85]["ratio_q1"], r[0.85]["ratio_q3"]) == (1.41, 0.98, 1.65)
    assert (r[0.93]["ratio_median"], r[0.93]["ratio_q1"], r[0.93]["ratio_q3"]) == (1.76, 1.38, 2.22)
    assert [r[t]["margin_slower"] for t in (0.85, 0.9, 0.93)] == [5, 3, 2]
    assert r["first_clear_lead"] == 25 and r["paired"][25] == (0.058, 0.02) and r["paired"][20] == (0.043, 0.023)


def test_arithmetic_in_solutions():
    assert round(0.775 - 0.757, 3) == 0.018 and round(0.813 - 0.757, 3) == 0.056
    assert round(0.968 - 0.954, 3) == 0.014 and round(0.927 - 0.892, 3) == 0.035
    assert round((0.862 - 0.640) / 40, 3) == 0.006  # about half a point per label
