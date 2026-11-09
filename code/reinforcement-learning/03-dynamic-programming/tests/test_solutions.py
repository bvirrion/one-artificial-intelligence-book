"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
spec = importlib.util.spec_from_file_location("dp_recharge", EXERCISES / "recharge.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True).stdout


def test_by_hand():
    a, b = 0.0, 0.0
    seen = []
    for _ in range(3):
        a, b = max(1 + 0.5 * a, 0.5 * b), 2 + 0.5 * a
        seen.append((a, b))
    assert seen == [(1, 2), (1.5, 2.5), (1.75, 2.75)]
    assert round(math.log(5e6) / math.log(1 / 0.9)) == 146 and math.ceil(math.log(5e6) / math.log(1 / 0.99)) == 1535
    assert 1 + 0.5 * 4 / 3 == pytest.approx(5 / 3)


def test_sweep_order():
    out = run("sweep_order.py")
    assert "two arrays:     50 sweeps, start 0.6173" in out and "in place, 0 up: 50 sweeps" in out
    assert "in place, down: 2 sweeps" in out and round(0.99**48, 4) == 0.6173


def test_modified_pi():
    out = run("modified_pi.py")
    for row in ("   1         1876     1876", "   2          938     1876", "   5          376     1880",
                "  20           94     1880", " 100           19     1900", "1000            3     3000"):
        assert row in out


def test_pi_rounds():
    out = run("pi_rounds.py")
    assert "lowest 2, median 3, highest 4" in out and "lowest 3, median 3, highest 4" in out


def test_recharge_by_hand_and_by_script():
    P, r = h.model()
    v = np.zeros(3)
    for expected in ((0, 1, 1), (0.9, 1.45, 1.9), (1.305, 2.0575, 2.5075)):
        v = (r + 0.9 * P @ v).max(axis=1)
        assert v == pytest.approx(expected)
    assert h.value_of(P, r, np.array([1, 1, 0]), 0.9) == pytest.approx((5.586, 6.207, 6.897), abs=1e-3)
    assert h.value_of(P, r, np.array([1, 0, 0]), 0.9) == pytest.approx((6.207, 6.897, 7.461), abs=1e-3)
    assert h.value_of(P, r, np.array([0, 0, 0]), 0.9) == pytest.approx((-17.672, -12.64, -8.524), abs=1e-3)
    assert round(1 + 0.45 * (5.586 + 6.207), 3) == 6.307


def test_recharge_table():
    out = run("recharge.py")
    for row in ("0.90  1e-01       40            23             43", "0.90  1e-03       84            69             89",
                "0.90  1e-06      150           138            158", "0.99  1e-01      647           230            652",
                "0.99  1e-03     1106           691           1112", "0.99  1e-06     1793          1382           1803",
                "0.5078", "tow 0.4: V* [6.478 7.119 7.642] policy [0 0 0]",
                "1   6.642  119.563   0.271  policy [1 0 0]", "8   3.019   54.350   0.000  policy [0 0 0]"):
        assert row in out


def test_recharge_precision_counts():
    P, r = h.model(0.4)
    eps = 0.01 * 0.1 / 1.8
    _, star, sweeps = h.value_iteration(P, r, 0.9, eps)
    assert sweeps == 90 and round(10 * math.log(np.abs(star).max() / eps)) == 95
    assert round(119.563 / 0.271) == 441
