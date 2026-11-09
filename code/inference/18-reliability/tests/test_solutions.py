"""Every number in chapter 18's solutions that does not depend on the machine, recomputed; the reference tests run
the exact exercise scripts and check what they print. Every exercise is exact: none runs the engine."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/18-reliability.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_arithmetic():
    month = 10 * 86400 * 30
    assert month == 25_920_000 and [round((1 - o) * month) for o in (0.99, 0.999, 0.9999)] == [259200, 25920, 2592]
    assert "259\\,200 requests" in SOL and "43.2 minutes" in SOL and 25920 // 600 == 43
    n = 100_000
    assert 0.0002 * n >= 2 * math.sqrt(0.001 * n) and 0.0002 * (n - 10_000) < 2 * math.sqrt(0.001 * (n - 10_000))
    assert 3**3 == 27 and 3**5 == 243 and "$3^3 = 27$" in SOL
    assert (20 - 16) / 16 == 0.25 and "25\\,\\% of the first attempts" in SOL
    assert 40 * 86400 * 30 // 1000 == 103_680 and round(30 / 21.7, 1) == 1.4 and "103\\,680 may miss" in SOL
    assert round(3.43 / 0.1) == 34 and round(8.40 / 0.1) == 84 and "burns at 34 and at 84" in SOL


@pytest.mark.reference
def test_exercises_1_to_3_reference():
    assert "or   43.2 minutes of complete outage" in run("ex1_budget.py")
    out = run("ex2_short_run.py")
    assert "seed 18:  1669 requests,   2 missed" in out and "33 missed" in out and "burn rate 19.10" in out
    assert "     5       32      243    1,024" in run("ex3_layers.py")


@pytest.mark.reference
def test_exercises_4_and_5_reference():
    out = run("ex4_queue.py")
    assert "queue of  100: answered in time after the cut 16.1/s, sent  16.1/s, recovered 1 s after the cut" in out
    assert "queue of 1000: answered in time after the cut  0.0/s, sent  64.6/s, recovered never" in out
    out = run("ex5_budget_size.py")
    assert "budget   1%: sent 16.1/s, answered in time 16.0/s, recovered 0 s after" in out
    assert "budget  30%: sent 20.9/s, answered in time  0.0/s, recovered never" in out
    assert "budget 100%: sent 31.8/s" in out


@pytest.mark.reference
def test_exercises_6_to_8_reference():
    out = run("ex6_hedge_after.py")
    assert "after p95 =  324 ms: p50    204 ms, p99    545 ms, copies  5.7% of the work" in out
    assert "after p90 =  288 ms: p50    259 ms, p99  17429 ms, copies 31.3% of the work" in out
    out = run("ex7_eject_threshold.py")
    assert "factor 2.0: fleet p99  437 ms; 50 s: worker 3 out" in out
    assert "(1.0, 1.0, 1.0, 1.0), factor 1.1: fleet p99  383 ms; 20 s: worker 3 out, p99 416 ms" in out
    assert "(1.0, 1.0, 1.0, 1.0), factor 1.5: fleet p99  357 ms; no worker out" in out
    out = run("ex8_alert_windows.py")
    assert "over 1.0: slow fault after 97 min; 0 alerts" in out and "over 1.0: slow fault after 8 min; 7 alerts" in out
    assert "over 2.0: slow fault after 165 min; 0 alerts" in out and "over 6.0: slow fault never" in out


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_fleet.py")
    assert "Part I: no hedging, 2.17% miss; burn rate 21.7" in out
    assert "p95 = 324 ms: 0.058% miss, burn rate  0.58, copies  5.7% of the work" in out
    assert "p97 = 378 ms: 0.066% miss, burn rate  0.66, copies  3.0% of the work" in out
    assert "a copy after p95 = 380 ms: 3.431% miss, copies 8.8% of the work" in out
    assert "unhedged miss 2.25%; hedged after p95 92.371% miss, copies 48.4% of the work" in out
