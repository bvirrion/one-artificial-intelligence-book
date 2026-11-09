"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_exercise_1():
    assert run("count_by_hand.py").splitlines() == ["(64, 10) 650", "(64, 128, 10) 9610", "(64, 128, 128, 10) 26122"]
    assert 9610 + 128 * 128 + 128 == 26122


def test_exercise_2():
    out = run("tied_keys.py")
    assert "numbers 24" in out and out.count("weight") == 3


def test_exercise_3():
    out = run("not_a_parameter.py")
    assert "gradient size on scale: True" in out and "scale moved: False" in out and "in the state dict: False" in out


@pytest.mark.reference
def test_exercises_4_5_6():
    assert "1.6e-17" in run("add_tanh.py")
    assert "1.7e-16" in run("momentum.py")
    out = run("module_list.py")
    assert "1218 parameters" in out and "loss 0.017" in out


def test_exercise_7():
    out = run("equivalent.py")
    assert "tests that fire: []" in out and "passes: True" in out and "fires on the mutant: True" in out


@pytest.mark.reference
def test_exercise_8():
    assert "9.7e-09" in run("float32.py")


def auditor():
    out = run("auditor.py")
    rows = {m[0].strip(): (float(m[1]), int(m[2])) for m in re.findall(r"^(.{26}) +([\d.]+) +(\d+)$", out, re.M)}
    return out, rows


@pytest.mark.reference
def test_problem():
    out, rows = auditor()
    assert rows["relu passes at zero"] == (1.0, 40)
    assert rows["mean forgets n"][0] == 0.015 and rows["backward in wrong order"][0] == 0.015
    assert rows["log inverted"] == (0.63, 1) and rows["unbroadcast leading mean"] == (0.762, 6)
    assert "one point: 0.481" in out and "ten points: 0.894" in out
    assert len(rows) == 12
    assert round(0.397 * 400) == 159


def test_problem_arithmetic():
    assert round(0.63**10, 4) == 0.0098 and round(0.762**10, 3) == 0.066
    assert round(0.762**10 * 40, 1) == 2.6 and round(0.63**10 * 40, 1) == 0.4
    assert math.ceil(math.log(0.01) / math.log(0.762)) == 17
    assert round(11 / 12, 3) == 0.917
