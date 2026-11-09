"""Every numerical answer in the solutions file, recomputed."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_exercise_2():
    assert 784 * 256 + 256 == 200960 and 256 * 256 + 256 == 65792 and 256 * 10 + 10 == 2570
    assert 200960 + 65792 + 2570 == 269322


def test_exercise_4():
    out = run("interpolate.py")
    assert "65         0.0012   0.0012" in out and "33         0.0048" in out


def test_exercise_5():
    assert run("abs_max.py").count("True") == 3


@pytest.mark.reference
def test_exercise_6():
    out = run("arrangement.py")
    assert "bound  137, seen [125, 125, 127, 123, 129]" in out and "bound    4, seen [4, 4, 4, 4, 3]" in out


@pytest.mark.reference
def test_exercise_7():
    out = run("square_activation.py")
    assert "best quadratic: mean squared error 0.1978" in out and out.count("mean squared error 0.1978") == 5


def test_problem_arithmetic():
    table = {k: (10 * k, 3 * (2**k - 1) + 1) for k in (2, 3, 4, 20)}
    assert table[2] == (20, 10) and table[3] == (30, 22) and table[4] == (40, 46)
    assert table[20] == (200, 3145726)


@pytest.mark.reference
def test_problem_table():
    out = run("regions_count.py")
    for row in ("(1, 8, 1)                  8      25  mean    8.0", "(1, 16, 1)                16      49  mean   14.9",
                "(1, 32, 1)                32      97  mean   29.6", "(1, 8, 8, 1)              16      97  mean   14.7",
                "(1, 4, 4, 4, 4, 1)        16      73  mean   10.2"):
        assert row in out
    assert "20          1048576              200    1048575    3145726" in " ".join(out.split("\n")) or "3145726" in out


@pytest.mark.reference
def test_exercise_8():
    out = run("overparam.py")
    assert "width  3:    40 parameters, mean squared error [0.0835, 0.0835, 0.0835]" in out
    assert "width 64:   772 parameters, mean squared error [0.0319, 0.0239, 0.0695]" in out
    assert "width 16:   196 parameters, mean squared error [0.0554, 0.0697, 0.0715]" in out
    assert 772 / 40 > 19
    sol = " ".join((HERE.parents[2] / "parts/deep-learning/solutions/07-multilayer-perceptrons.tex").read_text().split())
    sol = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", sol)
    assert "reaches 0.0554 to 0.0715" in sol and "reaches 0.0239 to 0.0695" in sol
