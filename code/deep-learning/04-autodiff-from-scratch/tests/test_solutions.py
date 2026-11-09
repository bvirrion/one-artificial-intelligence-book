"""Every numerical answer in the solutions file, recomputed."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/04-autodiff-from-scratch.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_exercise_1():
    a, b = 2.0, 3.0
    p, q, y = a * b, a * b + a, (a * b + a) * b
    assert (p, q, y) == (6.0, 8.0, 24.0)
    bar_q = b
    bar_p = bar_q
    assert bar_q + bar_p * b == b**2 + b == 12.0
    assert q + bar_p * a == 2 * a * b + a == 14.0


def test_exercise_3():
    a, b = np.ones((5, 2)), np.ones((2, 7))
    g = np.ones((5, 7))
    assert (g @ b.T).shape == (5, 2) and (a.T @ g).shape == (2, 7)


def test_exercise_4():
    out = run("add_pow.py")
    assert "d/dx x^3 at 2: 12.0" in out and "at 4: 0.25" in out and "sqrt(x) at 0: inf" in out
    assert "0 * sqrt(x) at 0: nan" in out and "+1 and -1: nan" in out


def test_exercise_5():
    out = run("unbroadcast_axes.py")
    assert "(2, 1, 3) + (4, 1) -> (2, 4, 3): first gets (2, 1, 3) of 4s, second (4, 1) of 6s" in out


def test_exercise_6():
    out = run("node_memory.py")
    per = int(out.split("multiply node: ")[1].split()[0])
    assert 400 < per < 650
    assert 509 * 540673 / 2**20 > 250
    assert round(3 * 64 * 64 * 8 / 2**20, 2) == 0.09
    assert "About 509 bytes per node" in SOL


def test_exercise_7():
    out = run("reverse_over_forward.py")
    assert "gradient at (2, 3): (12.0, 31.0)" in out and "row 1: (6.0, 4.0)" in out and "row 2: (4.0, 18.0)" in out


def test_exercise_8():
    out = run("shared_view.py")
    assert "da [3. 4.]" in out and "da [103. 104.]" in out and "y still says 11.0" in out


def test_problem():
    out = run("reverse_ledger.py")
    for row in ("  100     1    2543     254300       2543       508600  reverse",
                " 1000     1   25043   25043000      25043     50086000  reverse",
                "   20    20    1037      20740      20740        41480      tie",
                "    1   100    2642       2642     264200         5284  forward"):
        assert row in out
    assert "vjp calls on 1624 of 1693" in out
    assert round(25043 * 509 / 2**20, 1) == 12.2
    assert round(64 * 16 * 32 * 32 * 4 / 1e6, 2) == 4.19
    assert round(20 * 64 * 16 * 32 * 32 * 4 / 1e6) == 84 and round(84 / 4) == 21
    assert 2 * 10**6 * 1e-3 == 2000 and round(2000 / 60) == 33
    assert 10**12 * 8 == 8e12
