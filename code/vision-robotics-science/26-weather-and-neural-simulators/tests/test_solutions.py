"""The numbers the solutions quote, recomputed by their scripts (they train or load cached
models, so they are marked `reference`), and the hand computations."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("forcing.py", ("new climate: mean 2.48, spread 4.03", "learned (4) : 1 day 0.47, 5 days 3.07",
                    "numerical : 1 day 0.44, 5 days 3.99")),
    ("spread.py", ("perturbed by 0.02: day 2: error 0.50, spread 0.04 day 5: error 1.66, spread 0.17",
                   "perturbed by 0.10: day 2: error 0.51, spread 0.21 day 5: error 1.61, spread 0.73",
                   "perturbed by 0.50: day 2: error 0.59, spread 1.04 day 5: error 1.82, spread 2.13")),
    ("hybrid.py", ("numerical : 1 day 0.34, 5 days 2.83, 10 days 4.70",
                   "learned (1) : 1 day 0.32, 5 days 1.95, 10 days 3.91",
                   "hybrid : 1 day 0.11, 5 days 0.78, 10 days 2.76")),
    ("modes.py", ("4 frequencies: relative error 0.103, steepest fronts 92 (true 161)",
                  "8 frequencies: relative error 0.048, steepest fronts 96 (true 161)",
                  "12 frequencies: relative error 0.041, steepest fronts 102 (true 161)",
                  "24 frequencies: relative error 0.043, steepest fronts 102 (true 161)")),
    ("unroll_sweep.py", ("1 0.32 1.95 3.91", "2 0.30 1.82 3.80", "4 0.29 1.66 3.64",
                         "8 0.29 1.46 3.52")),
]


def test_hand_computations():
    assert round(2.8e-2 / 2.5e-5) == 1120 and f"{math.log2(1120):.2f}" == "10.13"
    assert f"{20 / math.log2(1120):.2f}" == "1.97" and round(math.log2(1e6), 2) == 19.93
    assert round(19.93 * 1.97) == 39
    assert round(1.5e-1 / 9.1e-5) == 1648 and f"{math.log2(1648):.2f}" == "10.69"
    assert f"{20 / 10.69:.2f}" == "1.87"
    assert [f"{1 - (a / b) ** 2:.2f}" for a, b in ((3.28, 3.63), (4.92, 3.64), (5.48, 3.61))] == \
        ["0.18", "-0.83", "-1.30"]
    assert f"{2 ** 0.5 * 3.64:.2f}" == "5.15"
    assert (12 * 32 * 32, 2 * 12 * 32 * 32, 4 * 2 * 12 * 32 * 32, 64 * 32 * 32) == \
        (12_288, 24_576, 98_304, 65_536)
    assert f"{math.log2(3.64 / 7.9e-7):.1f}" == "22.1" and round(1.9 * 22.1) == 42
    assert f"{1.9 * math.log2(36.4):.1f}" == "9.9"
    assert [f"{s / e:.2f}" for s, e in ((0.13, 0.29), (0.21, 0.51), (1.94, 3.19))] == \
        ["0.45", "0.41", "0.61"]
    assert round(2.83 - 1.66, 2) == 1.17 and round(3.99 - 3.07, 2) == 0.92
    assert "$t = 1.9 \\times \\log_2 36.4 = 9.9$ days" in SOL
    assert round(1 - 1.46 / 1.95, 2) == 0.25 and round(20.9 / 2.8, 1) == 7.5


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
