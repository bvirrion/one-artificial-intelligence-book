"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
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
    spec.loader.exec_module(module)
    return module


def test_logit():
    z, back, w, b = load("logit").main()
    assert f"{z:.4f}" == "2.1972" and f"{back:.4f}" == "0.9000"
    assert (f"{w[0]:.3f}", f"{w[1]:.3f}", f"{b:.3f}") == ("2.603", "1.877", "0.963")
    assert f"{2 * math.log(9) / math.hypot(*w):.3f}" == "1.369"
    assert f"{math.hypot(*w):.3f}" == "3.209"


def test_wrong_gradient():
    good, a, c = load("wrong_gradient").main()
    assert good < 1e-9 and f"{a:.2f}" == "101.21" and f"{c:.2f}" == "1.02"


def test_leak():
    a, b, c, _ = load("leak_scale").main()
    assert [f"{v:.3f}" for v in (a, b, c)] == ["0.964"] * 3


def test_rates():
    raw, scaled = load("rates").main()
    assert [f"{v:.4f}" for _, v in raw] == ["nan", "0.2910", "0.2051", "0.3058", "0.5253"]
    assert [f"{v:.4f}" for _, v in scaled] == ["nan", "0.0231", "0.0286", "0.0404"]


def test_two_classes():
    gap, accuracy = load("two_classes").main()
    assert gap < 1e-15 and f"{accuracy:.3f}" == "0.960"


def test_growth():
    rows = load("log_growth").main()
    assert [f"{n:.3f}" for _, n, _ in rows] == ["1.550", "1.979", "2.579", "3.272"]
    assert [f"{t:.2f}" for _, _, t in rows[1:]] == ["0.54", "0.76", "0.74"]


def test_permuted():
    a, b = load("permuted").main()
    assert f"{a:.4f}" == f"{b:.4f}" == "0.9572"


def test_dividend_small():
    d = load("dividend")
    kappa, steps = d.row(1.0)
    assert (round(kappa), steps) == (227, 2426)


@pytest.mark.reference
def test_dividend_table():
    d = load("dividend")
    rows, std = d.main()
    assert [(round(k), s) for _, k, s in rows] == [(227, 2426), (783, 8561), (1712, 18807), (4685, 51603),
                                                   (18622, 205340), (74369, 820289)]
    assert (round(std[0]), std[1]) == (8, 90)
    assert round(rows[-1][2] / std[1]) == 9114
    assert round(rows[-1][1] / std[0]) == 9388


@pytest.mark.reference
def test_dividend_extras():
    e = load("dividend").extras()
    assert f"{e['L ratio']:.2f}" == "9.54"
    assert f"{e['start gap']:.3f}" == "0.572"
    assert (round(e["no shift"][0]), e["no shift"][1]) == (401, 17952)
    assert round(e["kappa correlated"]) == 600
    assert f"{e['correlation']:.3f}" == "0.997"
    assert f"{e['kappa standardised']:.2f}" == "7.92"
