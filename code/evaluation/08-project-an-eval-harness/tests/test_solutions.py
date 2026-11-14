"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

import pytest
from lab.evalstats import holm, mde, z_for

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/08-project-an-eval-harness.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert holm([8.8e-05, 0.18, 0.71, 0.0022]) == [True, False, False, True]
    assert not any(holm([0.19, 0.091, 0.31, 0.19]))
    deff = ((0.973 - 0.743) / (0.886 - 0.830)) ** 2
    assert round(deff, 1) == 16.9 and round(600 / deff) == 36


def test_problem_arithmetic():
    assert round(z_for(1 - 0.0125), 3) == 2.498 and round(z_for(0.6), 3) == 0.842
    assert round(mde(0.527, 600, alpha=0.0125), 3) == 0.072
    assert round(0.072 * math.sqrt(16.9), 3) == 0.296 and round(0.046 * math.sqrt(16.3), 3) == 0.186
    seeds = [0.762, 0.773, 0.792, 0.782, 0.778]
    assert round(mean(seeds), 3) == 0.777 and round(math.sqrt(0.777 * 0.223 / 600), 3) == 0.017
    assert 0.010 / math.sqrt(4) == 0.005 and 0.010 / math.sqrt(5) < 0.005
    assert round(1 - mean([0.430, 0.438, 0.409]), 2) == 0.57
    assert "$3.340 \\times 0.527/\\sqrt{600} = 0.072$" in SOL and "$600/16.9 \\approx 36$" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    out = run("fifth_suite.py")
    assert "B new-words 0.725 [0.512, 0.938]" in out and "A new-words KeyError" in out
    out = run("sampled.py")
    assert "B t=0.7 by seed 0.762 0.773 0.792 0.782 0.778" in out
    assert "A t=0.7 by seed 0.842 0.842 0.842 0.842 0.842" in out and "eea17fdc1c84" in out
    out = run("judge_on_babble.py")
    assert "1-5 433 replies judge passes 0.464" in out and "6-15 446 replies judge passes 0.419" in out
    assert "replies that start like the word: 28 of 900" in out
    out = run("mutant_judge.py")
    assert "judge id kept: True point 0.430 own 0.534 compare: refused" in out
    assert "B - B: 0.105 [0.040, 0.169] p 0.00141" in out
    out = run("record_fields.py")
    assert "config model_id B:192e43c59d1c" in out and "config harness 1" in out
    out = run("budget.py")
    assert "tasks 600 0.527 16.9 0.072 independent, 0.296 clustered" in out
    assert "likelihood 300 0.490 1.0 0.094 independent, 0.094 clustered" in out
    assert "B on tasks by format 0.858 0.270 0.722 spread 0.588" in out
    assert "sd 0.010" in out and "free-form, judge 0.430 0.438 0.409" in out
