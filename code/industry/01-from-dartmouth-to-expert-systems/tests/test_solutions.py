"""Every number in chapter 1's solutions, recomputed or checked against the exercise scripts' output."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/industry/solutions/01-from-dartmouth-to-expert-systems.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def test_arithmetic():
    assert 7200 + 1400 + 2400 + 850 + 600 + 550 == 13000 and "add up to \\$13\\,000" in SOL
    assert round(8600 / 13000, 3) == 0.662 and round(13500 / 20) == 675
    assert round(1011 / 10000, 3) == 0.101 and round(54.2 / 10, 1) == 5.4


def test_exercises_exact():
    out = run("ex1_budget.py")
    assert "the six lines add up to $13,000" in out and "is 55.6% of it" in out and "is 57.7% of it" in out
    out = run("ex2_pocket.py")
    assert "right on 3 of 4" in out and "grid of 226,981 lines: the most any gets right is 3 of 4" in out
    out = run("ex3_trace.py")
    assert "round 2: rules that apply [1, 2, 4, 19], fire [4]" in out
    out = run("ex4_cycle.py")
    assert "AND: converged after pass 6" in out and "pass 3 ends where pass 2 ended" in out
    out = run("ex5_backward.py")
    assert "False after 2 questions" in out and "14 facts" in out
    out = run("ex8_audit.py")
    assert "19 rows; 19 cite" in out
    out = run("pb_promise.py")
    for s in ("$675 each", "0.556 of the printed total, 0.577 of the lines", "= 0.69", "0.101 of the first idea",
              "1.011 of the study group's goal", "$5 million a tested system", "5.4 billion a year",
              "1.1 of the plan, 1.3 with the extension", "0.7 of its term"):
        assert s in out, s


@pytest.mark.reference
def test_exercises_seeded():
    out = run("ex6_parity.py")
    assert "majority: 4 passes, final weights right on 8 of 8" in out and "right on 4 of 8" in out
    assert "hidden layer of 2 on 3-bit parity: 15 of 20" in out and "hidden layer of 3 on 3-bit parity: 20 of 20" in out
    out = run("ex7_growth.py")
    assert "pairs grow as rules^2.01" in out and "pairs grow as rules^1.03" in out
