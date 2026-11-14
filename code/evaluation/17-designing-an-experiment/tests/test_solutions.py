"""Every numerical answer in the solutions file, recomputed. The scripts reproduce exact digits
of cached runs (hundreds of runs when the cache is cold), so they are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/17-designing-an-experiment.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
z = NormalDist().inv_cdf


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert round(0.0027 / 0.0187, 2) == 0.14 and round(0.27 / 1.87, 2) == 0.14
    assert math.ceil(((z(0.975) + z(0.8)) * 0.41 / 0.5) ** 2) == 6
    assert round(((1.96 + 0.84) * 0.41 / 0.5) ** 2, 1) == 5.3
    assert 58 * math.ceil(1100 / 64) == 1044 and 30 * math.ceil(1100 / 32) == 1050
    assert round(1.33 + 1.07, 2) == 2.40


def test_problem_arithmetic():
    assert round(0.41 / math.sqrt(10), 2) == 0.13 and round(0.41 / math.sqrt(20), 3) == 0.092
    assert round(math.hypot(0.42, 0.45), 2) == 0.62 and round((0.62 / 0.41) ** 2, 1) == 2.3
    assert math.ceil((2.80 * 0.41 / 0.1) ** 2) == 132 and 132 * 2800 == 369600
    assert round((0.27 / 0.1) ** 2, 1) == 7.3 and round(369600 / 82600, 1) == 4.5
    assert round((0.68 / 0.39) ** 2, 1) == 3.0 and round(1 / math.sqrt(18), 2) == 0.24
    assert round(1.24 ** 2, 1) == 1.5 and 65 < 118 * 0.76 ** 2 < 75 and 175 < 118 * 1.24 ** 2 < 185
    assert round(((z(0.975) + z(0.8)) * 1) ** 2) == 8 and 120 < ((z(0.975) + z(0.8)) * 4) ** 2 < 130


@pytest.mark.reference
def test_scripts():
    out = run("single_runs.py")
    assert "from +1.00 to +3.33 points" in out and "at least +2.0 points: 48 of 100" in out
    assert "[2.0, 2.33, 2.67, 1.33, 1.67, 2.0, 2.0, 1.67, 1.33, 1.67]" in out
    out = run("other_changes.py")
    assert "batch 32 steps 1050 vs old +1.33 [+1.01, +1.66]" in out
    assert "epochs 40 steps 720 vs old +1.07 [+0.78, +1.36]" in out
    assert "both steps 1400 vs old +1.60 [+1.39, +1.81]" in out
    out = run("warmup_lengths.py")
    assert "warm-up 300: +0.77 [+0.17, +1.37]" in out and "warm-up 100: +0.57" in out
    assert "warm-up 25: +0.17" in out and "warm-up 200: +0.53" in out
    out = run("peeking.py")
    assert "in 129 of 2000" in out and "significant in 496 of 2000" in out
    out = run("cheap_registered.py")
    assert "10 epochs: +0.42 [+0.25, +0.58] points, not refuted; 14000 steps" in out
    assert "40 epochs: +0.23 [-0.00, +0.47] points, not refuted; 56000 steps" in out
    out = run("design.py")
    for row in ("5 0.68 365 127750", "10 0.39 118 82600", "20 0.45 157 219800",
                "40 0.41 132 369600"):
        assert row in out
    for text in ("48 of them show at least two", "$+0.77$ $[+0.17, +1.37]$",
                 "496 of 2\\,000", "118 and 82\\,600"):
        assert text in SOL, text
