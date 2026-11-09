"""The numbers the solutions quote, recomputed by their scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout


def test_loop_values():
    assert -7.4581 + 1 / (1 - 0.9) == pytest.approx(2.5419)
    assert -12.2479 + 1 / (1 - 0.99) == pytest.approx(87.7521)


def test_exo3_by_hand():
    xs = [0, 0, 0, 0.1, 0.2, 0.3, 5, 87]
    assert sum(xs) / 8 == pytest.approx(11.575)


def test_audit():
    out = run("audit.py")
    for row in ("largest |Q shaped - (Q - phi)|: 2.77", "policy, paid on leaving: [0, 0, 0, 1, 1]",
                "flat bonus of 0.4 on left, policy: [1, 0, 0, 0, 0] value at 2: 1.2947",
                "potential 3 at the end, policy: [0, 1, 1, 1, 1]", "from the middle: -0.352", "gap: 0.972"):
        assert row in out


def test_end_shift():
    out = run("end_shift.py")
    for row in (" 5.0   5.0    4.4550  0.0000", "-5.0  -5.0    0.0000  0.8100", " 2.0   0.0    1.8900  0.5400"):
        assert row in out


def test_cycle_threshold():
    out = run("cycle_threshold.py")
    assert "by bisection: 0.26761" in out
    assert "1 / (gamma / (1 - gamma^2) - 1): 0.26761" in out
    assert "c = 0.20  gap 0.0000" in out


def test_check_ends():
    out = run("check_ends.py")
    assert "fall ends  arrays against samples 0.000   terminated flags wrong 11" in out


@pytest.mark.reference
def test_hide_digits():
    out = run("hide.py")
    assert "0.95      -20.00   -9.733              0                  20" in out
    assert "0.99     -100.00  -12.248             20                  20" in out


@pytest.mark.reference
def test_shaping_speed_digits():
    out = run("shaping_speed.py")
    assert "cliff   safe       7600  [6281, 9183]" in out
    assert "open    none       2280  [2035, 2470]" in out
