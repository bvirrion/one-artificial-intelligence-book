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


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def test_exercise_1():
    assert math.sqrt(256 * 0.01**2) == pytest.approx(0.16)
    assert "1.564e-01" in out("s02_small_start") and "2.499e-02" in out("s02_small_start")
    assert 0.02499 / 0.1564 == pytest.approx(0.160, abs=5e-4)
    assert (1.132e-12 / 1.048e-8) ** 0.2 == pytest.approx(0.161, abs=5e-4)


def test_exercise_2():
    assert math.sqrt(2 / 912) == pytest.approx(0.0468, abs=5e-5)
    assert math.sqrt(2 / 784) == pytest.approx(0.0505, abs=5e-5)
    assert 1 / math.sqrt(3 * 784) == pytest.approx(0.0206, abs=5e-5)


def test_exercise_4():
    text = run("gain_tanh.py")
    for value in ("0.006", "0.164", "0.419", "0.652", "0.797", "0.910", "0.659"):
        assert value in text
    tanh = out("s07_xavier_tanh")
    assert "0.730  0.705" in tanh and "0.293  0.270" in tanh


def test_exercise_5():
    text = run("leaky.py")
    assert "0.3332" in text and "1.0000" in text
    assert 1 + 5 == 6


def test_exercise_7():
    text = run("fan_out.py")
    for value in ("0.844", "0.180", "4.773", "1.019"):
        assert value in text
    assert 2**-2.5 == pytest.approx(0.177, abs=5e-4) and 2**2.5 == pytest.approx(5.66, abs=5e-3)


@pytest.mark.reference
def test_exercise_6():
    text = run("spread.py")
    assert "0.790   1.545   4.087" in text and "0.027   0.225   2.488" in text
    assert 2.488 / 0.027 == pytest.approx(92, abs=1)


@pytest.mark.reference
def test_exercise_8():
    text = run("kill_rate.py")
    assert "0.05 0.03 0.00" in text and "0.84 0.38 0.72" in text and "1.715   0.300" in text
    assert text.count("2.301   0.083") == 2


def test_problem():
    budget = [math.log(1000) / abs(math.log(g)) for g in (0.5, 0.7, 0.9, 2**-0.5, 0.16, (1 / 6) ** 0.5)]
    assert [round(b, 1) for b in budget] == [10.0, 19.4, 65.6, 19.9, 3.8, 7.7]
    assert math.sqrt(4.990e-1 / 1.114e-6) == pytest.approx(669, abs=1)
    assert 2 ** (19 / 2) == pytest.approx(724, abs=1)
    assert 1 / math.sqrt(3 * 256) == pytest.approx(0.036, abs=5e-4)
    assert (341.9 - 286.0) / 341.9 == pytest.approx(0.16, abs=0.005)
    assert 0.225 / 2 == pytest.approx(1 / 9, abs=0.002)


@pytest.mark.reference
def test_problem_table():
    text = run("depth_budget.py")
    rows = re.findall(r"^\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\[(.*)\]$", text, re.M)
    measured = {g: float(m) for g, _, m, _ in rows}
    assert measured == {"0.50": 10.2, "0.70": 19.2, "0.80": 30.4, "0.90": 64.2, "0.95": 126.2, "0.98": 286.0}
    assert "[248, 309, 330, 290, 253]" in text
