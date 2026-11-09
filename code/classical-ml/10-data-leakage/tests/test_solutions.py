"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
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


def test_patients():
    plain, grouped = load("patients").main()
    assert round(plain, 3) == 0.912
    assert round(grouped, 3) == 0.470


def test_target_encoding():
    leaky, clean = load("target_encoding").main()
    assert round(leaky, 3) == 0.779
    assert round(clean, 3) == 0.514


def test_encoding_mutant_with_a_fresh_table():
    assert abs(load("target_encoding").main(seed=1)[0] - 0.5) > 0.15


def test_reweight_small():
    plain, weighted, truth = load("reweight").main(seeds=5)
    assert abs(weighted - truth) < abs(plain - truth) / 3


@pytest.mark.reference
def test_proxy_table():
    rows = load("proxy").main()
    assert [round(r[1], 3) for r in rows][1:] == [0.987, 0.930, 0.791, 0.560, 0.094]
    assert [round(r[2], 3) for r in rows][1:] == [0.988, 0.958, 0.915, 0.867, 0.821]


@pytest.mark.reference
def test_scaler_shift():
    rows = load("scaler_shift").main()
    assert [round(v, 4) for v in rows[0][1:]] == [0.7542, 0.7540, 0.7180]
    assert [round(v, 4) for v in rows[1][1:]] == [0.7520, 0.7521, 0.7181]


@pytest.mark.reference
def test_permuted():
    honest, leaky = load("permuted").main()
    assert (round(honest, 3), round(leaky, 3)) == (0.498, 0.959)


@pytest.mark.reference
def test_reweight():
    assert [round(v, 2) for v in load("reweight").main()] == [2.14, 7.72, 7.20]


@pytest.mark.reference
def test_inflation():
    assert round(load("inflation").fake(100, 5000), 3) == 0.932
    assert round(load("inflation").fake(400, 5000), 3) == 0.805


@pytest.mark.reference
def test_scorecard():
    rows = {r[0][0]: r for r in load("four_audits").scorecard()}
    assert [round(rows[k][1], 3) for k in "ABCD"] == [0.929, 0.950, 0.926, 0.959]
    assert [round(rows[k][2], 3) for k in "ABCD"] == [0.707, 0.644, 0.356, 0.503]
