"""Every numerical answer in the solutions file, recomputed. The retry and fleet scripts are
fast; the correction and no-reorder runs train pocket models and are `reference` tests. The
grading-cost script prints timings and is checked for its shape only."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# the term links unwrapped: \omterm{label}{text} reads as its text
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{([^{}]*)\}", r"\1",
                      (ROOT / "parts/post-training/solutions/20-scaling-rl-infrastructure.tex")
                      .read_text(encoding="utf8")).split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(200 / 4.5) == 44 and round(2 * 200 / 4.5) == 89
    assert round(88 / 118, 2) == 0.75 and round(118 / 4.5) == 26 and round(30 / 4.5) == 7
    assert round(0.014 / 0.028, 2) == 0.5 and round(0.012 / 0.028, 2) == 0.43
    assert round(0.013 / (0.024 + 0.056 + 0.013), 2) == 0.14
    mean = math.exp(0.5**2 / 2)
    assert round(mean, 2) == 1.13 and round(math.exp(1.5**2 / 2), 2) == 3.08
    assert round(32 * 0.9 * mean, 1) == 32.6 and round(32 * 0.9 * 0.3 * mean, 1) == 9.8
    assert round(32 * 0.9, 1) == 28.8 and round(32 * 0.9 * 0.3, 1) == 8.6
    assert round(28.8 * 1.47) == 42 and round(42 / 16, 1) == 2.6
    assert round(0.3 * 3.08, 2) == 0.92
    assert round(32 * 0.9 * 0.3 * math.exp(1.5**2 / 2), 1) == 26.6
    for text in ("$n_s \\ge 32 \\cdot 0.9 \\cdot 1.133 = 32.6$", "$88/118 = 0.75$", "$28.8 \\times 1.47 = 42$",
                 "$0.3 \\times 3.08 = 0.92$"):
        assert text in SOL, text


def test_grade_cost_right_program_runs_every_test():
    out = run("grade_cost.py")
    assert "right 'x2*' reward 1" in out and "'x0mx+' reward 0" in out
    ms = [float(w) for w, nxt in zip(out.split(), out.split()[1:], strict=False) if nxt == "ms"]
    assert ms[0] > 5 * max(ms[1:])


def test_retry_delivers_twice():
    out = run("retry.py")
    assert "gave up: timed out" in out
    assert "[('reward', 0), ('reward', 1), ('reward', 1)]" in out
    assert "Two copies of batch 1 arrive" in SOL


def test_fleet_rows():
    out = run("fleet.py")
    for row in ("29 9 0.5 4 77% 97% 93% 2.98", "33 10 0.5 4 83% 92% 90% 2.99",
                "33 10 0.5 8 90% 100% 98% 4.27", "33 10 1.5 4 34% 38% 100% 2.99",
                "33 27 1.5 4 68% 75% 75% 2.99", "33 27 1.5 8 87% 95% 96% 6.13"):
        assert row in out, row
    for text in ("77 percent for 29 samplers and 9 graders and 83 percent for 33 and 10",
                 "A bound of 8 gives 90 percent", "falls to 34 percent",
                 "68 percent with a bound of 4 and 87 with a bound of 8, at a staleness of 6.1"):
        assert text in SOL, text


@pytest.mark.reference
def test_correction_recovers_most_of_the_loss():
    out = run("corrected.py")
    assert "no correction (s06) 0.13 0.04 0.21 0.13" in out
    assert "ratio clipped at 1.2 0.53 0.07 0.44 0.44" in out
    assert "0.53, 0.07 and 0.44 with the ratio clipped at 1.2" in SOL


@pytest.mark.reference
def test_no_reorder():
    out = run("no_reorder.py")
    lines = [line for line in out.split("match by") if line.strip()]
    assert lines[0].split(":")[1] == lines[1].split(":")[1]  # position without reorder = id
    assert "0.450 -> 0.540 -> 0.545" in lines[0] and "0.450 -> 0.320 -> 0.135" in lines[2]
    assert "0.450, 0.320 and 0.135 by position with the reordering grader" in SOL
