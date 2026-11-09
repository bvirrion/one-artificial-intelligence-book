"""Every numerical answer in the solutions file, recomputed. Those that train networks are `reference`:
their digits depend on the processor's floating-point order."""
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


def test_ece_by_hand():
    assert load("ece_by_hand").main() == ([(0.5, 0.6, 0.64), (0.5, 0.8, 0.918)], 0.079)
    assert round(0.5 * 0.04 + 0.5 * 0.118, 3) == 0.079


def test_temperature_by_hand():
    assert load("temperature_by_hand").main() == [0.9526, 0.8176, 0.6366]


def test_brier_base():
    assert load("brier_base").main() == (0.2372, 0.2372, 0.25)


def test_weight_correction():
    out = load("weight_correction").main()
    assert out == (1.386, 1.386, 0.001, 0.0004)


def test_proper():
    assert load("proper").main() == {"Brier": 0.7, "log loss": 0.7, "absolute": 0.999}


@pytest.mark.reference
def test_platt_vs_isotonic():
    assert load("platt_vs_isotonic").main() == {25: (0.474, 1.884), 100: (0.424, 0.737), 400: (0.414, 0.522),
                                                 1000: (0.413, 0.445)}


@pytest.mark.reference
def test_equal_mass():
    assert load("equal_mass").main() == (0.143, 0.141, (0.0124, 0.02))


@pytest.mark.reference
def test_ensemble_size():
    out = load("ensemble_size").main()
    assert out == {1: (0.143, 0.865, 0.032, 5.35), 2: (0.115, 0.717, 0.034, 4.29), 3: (0.102, 0.66, 0.041, 3.97),
                   4: (0.102, 0.634, 0.048, 3.8), 5: (0.099, 0.618, 0.038, 3.67)}
    assert all(out[k][3] > out[k + 1][3] for k in range(1, 5))


@pytest.mark.reference
def test_weekend():
    out = load("weekend").main()
    assert out == {"coverage": (0.9002, 0.0122, 0.8685, 0.9275), "theory": (0.9001, 0.0095, 0.0116), "size": 1.24,
                   "empty": 0.0, "blurred": (0.7895, 1.161), "bound": 0.901}
    mean, spread = out["coverage"][:2]
    assert abs(mean - 901 / 1001) < 3 * spread / np.sqrt(200)  # the named result
    assert abs(spread - out["theory"][2]) < out["theory"][2] / 4
    assert round(901 / 1001, 4) == 0.9001
