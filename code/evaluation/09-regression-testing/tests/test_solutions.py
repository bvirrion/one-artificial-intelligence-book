"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.evalstats import holm, mde
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/09-regression-testing.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(638 / 3000, 3) == 0.213 and round(248 / 2517, 3) == 0.099
    assert round((195 - 248) / 3000, 4) == -0.0177 and (83 + 64 + 102) / 500 == 0.498
    assert round(norm.ppf(0.99), 3) == 2.326
    assert round(2.326 * math.sqrt(2) * 0.0133, 3) == 0.044
    assert round(0.0133 * math.sqrt(1 + 1 / 21), 4) == 0.0136
    assert round(0.0133 * math.sqrt(2), 4) == 0.0188 and round(2.326 * 0.0136, 3) == 0.032
    assert holm([0.0067, 0.041, 0.15, 0.23, 0.49, 0.77, 1]) == [True] + [False] * 6
    assert round(0.05 / 6, 4) == 0.0083 and round(0.05 / 12, 4) == 0.0042
    assert round(0.05 / 18, 4) == 0.0028


def test_problem_arithmetic():
    assert round(0.457 / math.sqrt(200), 3) == 0.032
    assert round(0.457 / math.sqrt(2422), 4) == 0.0093 and round(0.016 / 0.0093, 1) == 1.7
    z = norm.ppf(1 - 0.05 / 7)
    assert round(z, 3) == 2.450 and round(z + norm.ppf(0.8), 2) == 3.29
    assert round(mde(0.457, 200, alpha=2 * 0.05 / 7), 3) == 0.106
    assert round((3.29 * 0.457 / 0.10) ** 2) == 226
    assert round(1 - 0.95**7, 2) == 0.30
    assert 544 + 1418 + 846 + 1002 + 1177 + 1185 + 1217 == 7389
    assert "7\\,389 in all" in SOL and "$n = (3.29 \\times 0.457/0.10)^2 \\approx 226$" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    out = run("replay_check.py")
    assert "batch 64: score 0.847 recorded 0.847 replies that differ 0 of 600" in out
    assert "batch 7: score 0.847 recorded 0.847 replies that differ 0 of 600" in out
    assert "model id B:192e43c59d1c" in out and "recording id B:2d4c83d5e853" in out
    out = run("few_seeds.py")
    assert "3 0.027 0.010 to 0.048 0.067 0.290" in out and "5 0.030 0.018 to 0.042 0.048 0.188" in out
    assert "10 0.031 0.024 to 0.037 0.048 0.105" in out
    out = run("echo_lengths.py")
    assert "echo, 8 letters n 200 B 0.720 candidate - B -0.050 p 0.15" in out
    assert "REGRESSION" not in out
    out = run("slice_sizes.py")
    assert "plural -y to -ies n 172 sd 0.533 needs 1418 items words: 172 seen, 20 new" in out
    assert "add, no carry n 55 sd 0.330 needs 544 items" in out
    assert "echo, 8 letters n 200 sd 0.487 needs 1185 items words: 603 seen, 54 new" in out
    out = run("discovered.py")
    assert "groups of 20 or more: 18; worst: plural words ending in 'y', n 30" in out
    assert "-0.267, p 0.005" in out and "below 0.05 alone: 5; after Holm over 18: 0" in out
    assert "fresh items: candidate - B: -0.068 [-0.147, 0.010] p 0.088 n 176" in out
    out = run("operating.py")
    assert "churn: 0.209 of items differ; sd 0.457" in out
    assert "200 0.22 0.75 0.98 0.106" in out and "250 0.32 0.87 1.00 0.095" in out
    assert "a release blocked in 0.101" in out
