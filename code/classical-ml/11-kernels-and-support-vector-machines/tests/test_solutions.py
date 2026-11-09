"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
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
    spec.loader.exec_module(module)
    return module


def test_self_vote():
    clean, copies = load("knn_self").main()
    assert clean == 1.0
    assert round(copies, 3) == 0.909


def test_margin_by_hand():
    w, b, alpha, margin = load("margin_hand").main()
    assert np.allclose(w, [1, 1], atol=1e-3)
    assert abs(b + 1) < 1e-3
    assert round(margin, 4) == 1.4142
    assert np.allclose(alpha, [1, 0, 1, 0], atol=1e-3)


def test_kkt():
    r = load("kkt").main()
    assert r["free"] == 3
    assert r["at C"] == 45
    assert r["free worst"] < 1e-4
    assert r["zero min"] >= 1.0
    assert r["C max"] <= 1.0


def test_comb_formula_and_sizes():
    assert [math.comb(d + 3, 3) for d in (10, 30, 60, 100, 200)] == [286, 5456, 39711, 176851, 1373701]
    assert abs(1373701 * 200 * 8 / 1e9 - 2.2) < 0.01


def test_closure():
    r = load("closure").main()
    assert all(r[k] > -1e-6 for k in ("rbf", "sum", "product", "scaled by 3"))
    assert round(r["difference"]) == -1171


def test_bill_arithmetic():
    limits = load("gram_bill").limits()
    assert limits == {1.5: 13693, 4: 22360, 19: 48733}
    assert abs((1e6 / 16000) ** 1.76 - 1450) < 30
    assert abs((1e6 / 16000) ** 1.76 * 4.62 / 3600 - 1.9) < 0.1


@pytest.mark.reference
def test_concentrate():
    rows = load("concentrate").main()
    assert [round(s, 4) for _, s in rows] == [0.4484, 0.1801, 0.0551, 0.0173]


@pytest.mark.reference
def test_loo():
    assert load("loo_bound").main() == (3, 100, 0, 3)


@pytest.mark.reference
def test_gamma_limit():
    rows, mean = load("gamma_limits").main()
    assert round(mean * 300) == 10
    assert round(rows[-1][4], 3) == 0.065
    assert rows[-1][3] == 1.0


@pytest.mark.reference
def test_bill_accuracy():
    G = load("gram_bill")
    rows = G.main(sizes=(1000, 4000))
    assert [round(r[4], 3) for r in rows] == [0.797, 0.853]
    assert [round(r[6], 3) for r in rows] == [0.783, 0.795]
