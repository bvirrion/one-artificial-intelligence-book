"""Every numerical answer in the solutions file, recomputed."""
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


def test_by_hand():
    values = [round(v, 3) for v in load("by_hand").main()]
    assert values == [0.375, 0.811, 0.656, 1.561, 0.208, 0.467]


def test_misclassification_ties_and_gini_does_not():
    m = load("misclass").main()
    assert m["error"] == (0.25, 0.25)
    assert round(m["gini"][1], 4) == 0.3333 and round(m["entropy"][1], 4) == 0.6887


def test_monotone_maps():
    assert load("monotone").main() == {"affine": 1.0, "log": 1.0, "cube": 1.0}


def test_chequerboard():
    rows = load("xor").main()
    assert max(r[0] for r in rows) < 0.011
    assert sum(abs(r[1]) < 0.1 for r in rows) == 2 and sum(r[2] > 0.95 for r in rows) == 2
    assert min(r[4] for r in rows) > 0.96 and [r[3] for r in rows][:2] == [4, 8]


def test_min_rows():
    rows = load("min_rows").main()
    assert [r[1] for r in rows] == [43, 34, 29, 23, 19, 16]
    assert round(rows[-1][2], 3) == 0.886 and round(rows[-1][3], 3) == 0.930


def test_diabetes():
    rows, line = load("diabetes").main()
    assert [round(r[2], 3) for r in rows] == [0.18, 0.319, 0.284, 0.254, 0.118, 0.039]
    assert round(line, 3) == 0.387


def test_rotate_feature():
    rows = load("rotate_feature").main()
    assert [(r[1], r[3]) for r in rows] == [(2, 2), (26, 16), (37, 2)]


def test_greedy_gap():
    out = load("greedy_gap").main()
    assert out["board"] == (0.535, 1.0)
    assert round(out["cancer"][0], 3) == 0.942 and round(out["cancer"][1], 3) == 0.961


def test_id_trap():
    one, two, three, four, five = load("id_trap").main()
    assert five == (13, 0)
    assert np.isclose(one[0], one[1]) and np.isclose(one[2], one[3])
    assert round(one[0], 3) == 0.953 and round(one[3], 3) == 8.414
    ks = {r[0]: r for r in two}
    assert abs(ks[4][1] - ks[4][2]) < 1e-3 and ks[341][1] == pytest.approx(one[0])
    assert round(ks[100][1], 3) == 0.267 and round(ks[100][2], 3) == 0.209
    assert round(three[3], 3) == 0.996 and round(three[4], 3) == round(three[5], 3) == 0.580
    assert [round(v, 3) for v in four[:5]] == [0.013, 0.073, 0.174, 0.007, 0.287]
    assert abs(four[5] - 0.3185) < 1e-4 and four[6] == 19
