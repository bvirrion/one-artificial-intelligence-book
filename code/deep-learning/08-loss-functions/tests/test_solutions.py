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


def floor(classes):
    return -math.log(math.e / (math.e + classes - 1))


def test_exercises_1_and_2():
    out = run("first_losses.py")
    for classes, ln, low in ((2, "0.6931", "0.3133"), (100, "4.6052", "3.6222"), (1000, "6.9078", "5.9095")):
        assert ln in out and low in out
        assert math.log(classes) == pytest.approx(float(ln), abs=1e-4)
        assert floor(classes) == pytest.approx(float(low), abs=1e-4)
    assert math.log(2) - floor(2) == pytest.approx(0.38, abs=0.005)
    assert math.log(100) - floor(100) == pytest.approx(0.98, abs=0.005)
    assert 1 + math.log(100 / (math.e + 99)) == pytest.approx(math.log(100) - floor(100))


def test_exercise_3():
    p = math.exp(-12) / (1 + math.exp(-12))
    assert p == pytest.approx(6.14e-6, abs=1e-8)
    assert 2 * p * (1 - p) == pytest.approx(1.23e-5, abs=1e-7)
    assert 80_000 < 1 / (2 * p * (1 - p)) < 82_000


def test_exercise_4():
    assert "0.8018" in run("soft_targets.py")
    assert -sum(t * math.log(t) for t in (0.7, 0.2, 0.1)) == pytest.approx(0.8018, abs=1e-4)


def test_exercise_5():
    out = run("class_weights.py")
    assert "0.04858" in out and "0.3544" in out and "0.5907" in out
    assert (3 * 0.0486 + 0.3133 + 1.3133) / 5 == pytest.approx(0.3545, abs=1e-4)


def test_exercise_7():
    rows = re.findall(r"^\s*(\d+)\s+[\d.]+\s+-[\d.]+\s+-[\d.]+\s+([\d.]+)\s+([\d.]+)$", run("many_classes.py"), re.M)
    assert len(rows) == 8
    assert all(ratio == formula for _, ratio, formula in rows)
    assert ("10", "0.003243", "0.003243") in rows


@pytest.mark.reference
def test_exercise_6():
    out = run("huber_delta.py")
    for text in ("1.996", "1.010", "1.991", "1.061", "1.819", "1.892"):
        assert text in out


@pytest.mark.reference
def test_exercise_8():
    out = run("temperature.py")
    for text in ("2.018", "0.203", "0.170", "0.948", "0.972", "0.930"):
        assert text in out


def test_problem_paper_numbers():
    p = math.exp(-4) / (1 + math.exp(-4))
    assert p == pytest.approx(0.017986, abs=1e-6)
    assert 2 * p * (1 - p) ** 2 == pytest.approx(0.03469, abs=1e-5)
    assert [round((math.exp(z) - 1) / 2) for z in (6, 8, 10, 12)] == [201, 1490, 11013, 81377]
    assert math.log(math.exp(12) - 2000) == pytest.approx(11.988, abs=1e-3)
    assert round(11034 / 11) == 1003


def test_problem_path_of_cross_entropy():
    z, path = -10.0, []
    while z < 0:
        step = 1 - math.exp(z) / (math.exp(z) + 1)
        path.append((z, step))
        z += step
    assert len(path) == 11
    assert path[9][0] == pytest.approx(-1.19, abs=0.01) and path[9][1] == pytest.approx(0.77, abs=0.01)
    assert path[10][0] == pytest.approx(-0.42, abs=0.01) and path[10][1] == pytest.approx(0.60, abs=0.01)


@pytest.mark.reference
def test_problem_table():
    out = run("confident.py")
    for text in ("11034", "1507", "214", "0.03469", "0.000670"):
        assert text in out
