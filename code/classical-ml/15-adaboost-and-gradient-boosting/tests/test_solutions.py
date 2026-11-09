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


def test_half():
    assert np.allclose(load("half").main(), 0.5, atol=1e-12)


def test_cancer_stumps():
    rows = load("cancer_stumps").main()
    assert [round(r[1], 3) for r in rows] == [0.930, 0.974, 1.0, 1.0, 1.0]
    assert [round(r[2], 3) for r in rows] == [0.904, 0.943, 0.965, 0.978, 0.978]


def test_logistic_noise():
    rows = load("logistic_noise").main()
    assert [round(r[1], 3) for r in rows] == [0.061, 0.050, 0.038]
    assert [round(r[2], 3) for r in rows] == [0.156, 0.245, 0.309]


def test_absolute():
    out, wild = load("absolute").main()
    assert wild == 110
    assert [round(v, 3) for v in out["squared"]] == [2.403, -2.896]
    assert [round(v, 3) for v in out["absolute"]] == [0.944, -0.127]


def test_newton_leaf():
    out = load("newton_leaf").main()
    assert [round(v, 3) for k in ((20, False), (50, False), (200, False)) for v in out[k]] == [
        0.394, 0.415, 0.241, 0.287, 0.088, 0.174]
    assert [round(v, 3) for k in ((20, True), (50, True), (200, True)) for v in out[k]] == [
        0.123, 0.191, 0.030, 0.130, 0.001, 0.126]


def test_rate_limit():
    out, within = load("rate_limit").main()
    assert round(within, 3) == 14.306
    assert [round(v, 3) for v in out[1.9]] == [23.093, 14.306] and round(out[2.0][1], 3) == 25.154
    assert round(out[2.1][0], 3) == 27.432 and round(out[2.1][1]) == 149506
    assert abs(out[2.1][1] - (within + (out[2.0][0] - within) * 1.1**100)) < 1


def test_exp_loss():
    rows = load("exp_loss").main()
    assert [round(r[1], 5) for r in rows] == [0.97077, 0.63954, 0.21471]
    assert all(abs(r[1] - r[2]) < 1e-12 for r in rows)


@pytest.mark.reference
def test_weak_bound():
    out = load("weak_bound").main()
    d, c, n = out["disc"], out["cancer"], out["noisy disc"]
    assert (d["first zero"], d["product below 1/n"], d["exp bound below 1/n"]) == (296, 1941, 1975)
    assert (round(d["gamma first"], 3), round(d["gamma min until zero"], 3), round(d["formula with that gamma"])) == (
        0.107, 0.034, 2995)
    assert (c["n"], c["first zero"], c["product below 1/n"], c["exp bound below 1/n"]) == (341, 25, 61, 76)
    assert (round(c["gamma first"], 3), round(c["gamma min until zero"], 3), round(c["formula with that gamma"])) == (
        0.430, 0.153, 125)
    assert n["first zero"] is None and round(n["train error at end"], 3) == 0.066
    assert round(n["gamma min until zero"], 4) == 0.0071 and round(n["formula with that gamma"]) == 69242
    assert round(n["mean exp loss"], 4) == round(n["product at end"], 4) == 0.3132


def test_weak_bound_small():
    wb = load("weak_bound")
    X, y = load("half").disc(300, 3)
    s = wb.summary(X, y, 300)
    assert s["n"] == 300 and abs(s["mean exp loss"] - s["product at end"]) < 1e-9
    assert s["first zero"] is None or s["product below 1/n"] is None or s["first zero"] <= s["product below 1/n"]
