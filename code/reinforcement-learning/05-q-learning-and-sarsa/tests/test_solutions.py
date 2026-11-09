"""The numbers the solutions quote, recomputed by their scripts."""
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
sys.path.insert(0, str(EXERCISES))
from common import functions  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True).stdout


def test_hand_updates():
    row = [-5.0, -3.0, -8.0, -4.0]
    assert -6 + 0.5 * (-1 + row[2] + 6) == -7.5
    assert -6 + 0.5 * (-1 + max(row) + 6) == -5.0
    assert -6 + 0.5 * (-1 + 0.1 * sum(row) / 4 + 0.9 * max(row) + 6) == pytest.approx(-5.1)


def test_expected_at_zero():
    g = functions("s08_expected_sarsa.py", '\n\nprint("mean return')
    assert g["expected_sarsa"](random.Random(3), 100, 0.5, 0.0)[0] == g["q_learning"](random.Random(3), 100, 0.5, 0.0)[0]


def test_jump_threshold():
    g = functions("s15_fall_ends.py", '\n\nprint("cost')
    g["FALL_ENDS"] = True
    g["FALL"] = 12.0
    assert max(g["q_learning"](random.Random(0))[0][36]) == pytest.approx(-12.0)
    g["FALL"] = 14.0
    assert max(g["q_learning"](random.Random(0))[0][36]) == pytest.approx(-13.0)


def test_slip_path():
    out = run("slip_path.py")
    for row in ("0.005                    2              -14.53", "0.010                    1              -15.44",
                "0.100                    1              -20.71"):
        assert row in out


def test_soft_best():
    out = run("soft_best.py")
    for row in ("0.10                -45.80          -20.71        5", "0.01                -16.07          -15.44        2",
                "0.20                -83.48          -28.63        6"):
        assert row in out


def test_rate():
    out = run("rate.py")
    for row in ("1/n       10000        4.7092  65.233", "1/n^0.7   10000        0.0000   8.697"):
        assert row in out


@pytest.mark.reference
def test_corridor_digits():
    out = run("corridor.py")
    for row in ("0.200      -82.75     -117.00      -31.32", "crossing, exact: 0.00760", "0.00766",
                "drop     10: exact crossing 0.05178, rule 0.05517", "0.002  13:  58  15:  31  other:  11",
                "0.020  13:   0  15: 100  other:   0", "0.100  13:   0  15:  78  other:  22"):
        assert row in out


def test_corridor_formula_small():
    source = (EXERCISES / "corridor.py").read_text(encoding="utf8").split('\nedge, safe = ROWS - 2')[0]
    names = {"__file__": str(EXERCISES / "corridor.py")}
    exec(source, names)
    assert names["closed"](0.1) == pytest.approx(-43.05, abs=0.01)
    assert names["exact"](0.1, 2) == pytest.approx(-51.81, abs=0.01)
    assert names["exact"](0.0, 2) == pytest.approx(-13.0, abs=1e-6)
    assert names["exact"](0.0, 1) == pytest.approx(-15.0, abs=1e-6)


@pytest.mark.reference
def test_behaviour_mix_digits():
    out = run("behaviour_mix.py")
    assert "0.05   1400.0  2600.0  2900.0" in out
    assert "1.00   5600.0 28900.0 60000.0" in out


@pytest.mark.reference
def test_alpha_decay_digits():
    out = run("alpha_decay.py")
    assert "0.5 0.7  3000    0   -17.0" in out
