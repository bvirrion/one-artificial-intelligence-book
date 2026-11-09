"""Every number in chapter 14's solutions that does not depend on the machine, recomputed; the reference tests run
the exercise scripts and check what they print (all are exact: the simulator, counting, and greedy tokens)."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/14-routing-and-multi-model-serving.tex").read_text(encoding="utf8")
               .split())


def test_exercise_3_arithmetic():
    params = 32 * 4 * 8 * (4096 + 4096)
    assert params == 8_388_608 and 2 * params == 16_777_216 and int(1e9 // (2 * params)) == 59
    assert round(1000 * 2 * params / 25e9, 2) == 0.67 and round(13.4e9 / (2 * params)) == 799
    assert "8\\,388\\,608 parameters, 16\\,777\\,216 bytes" in SOL


def test_exercise_2_arithmetic():
    assert round(100 * 16 / 17, 1) == 94.1 and round(100 / 17, 1) == 5.9 and "$1/17 = 5.9\\,\\%$" in SOL


def test_exercise_4_arithmetic():
    assert round(2.428 / 0.144) == 17 and "a factor of 17" in SOL


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_1_reference():
    out = run("ex1_count_sends.py")
    assert "counting its sends, 0.5 s     0.142  0.141  0.145  0.859" in out and "0.142, 0.141, 0.145 and 0.859" in SOL


@pytest.mark.reference
def test_exercise_2_reference():
    out = run("ex2_join.py")
    assert "modulo 16 to 17: 94.1%" in out and "ring of 16 to 17: 5.6% move, of which 5593 of 5593" in out
    assert "busiest 3.17 x mean, quietest 0.15" in out and "busiest 1.17 x mean, quietest 0.82" in out


@pytest.mark.reference
def test_exercise_4_reference():
    out = run("ex4_d_choices.py")
    for row in (" 2                0.144       0.380", "16                0.140       6.371"):
        assert row in out


@pytest.mark.reference
def test_exercise_5_reference():
    for line in run("ex5_fleet_size.py").splitlines()[1:]:
        n, *hits = line.split()
        assert f"{n} & " + " & ".join(h.replace("%", "\\,\\%") for h in hits) in SOL


@pytest.mark.reference
def test_exercise_6_reference():
    out = run("ex6_subtract.py")
    assert "25,178 of 67,584; largest 1.64e-06" in out and "answers without an adapter unchanged: True" in out


@pytest.mark.reference
def test_exercise_8_reference():
    out = run("ex8_tokens.py")
    assert "130 least tokens, oracle   p50     27.7  p90    167.6  p99    450.7" in out
    assert "70 least requests         p50      3.2  p90      6.1" in out


def test_exercise_7_arithmetic():
    slope = 40 * 0.8 * 2 * math.pi
    assert round(slope) == 201 and round(8 * 600 / slope) == 24 and round(8 * 1200 / slope) == 48
    assert "$8P/201 \\approx 0.04P$" in SOL


@pytest.mark.reference
def test_exercise_7_reference():
    for line in run("ex7_pool_lag.py").splitlines()[1:]:
        assert " & ".join(line.split()) + " \\\\" in SOL


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_router.py")
    for line in ("worse from 500 ms, 16.2 requests to the fleet, 4.06 per worker",
                 "worse from 100 ms, 13.0 requests to the fleet, 0.81 per worker",
                 "worse from 50 ms, 26.0 requests to the fleet, 0.41 per worker"):
        assert line in out
    for line in out.split("== Part II")[1].split("== Part III")[0].splitlines()[2:]:
        *name, a, b, c, d, e, f = line.split()
        assert " & ".join([a, b, c, d, e, f]) in SOL
    assert "p90    3.8 ms" in out and "p90    3.9 ms  p99    7.1 ms" in out
