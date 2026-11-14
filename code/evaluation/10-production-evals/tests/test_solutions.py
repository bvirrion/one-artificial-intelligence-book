"""Every numerical answer in the solutions file, recomputed. Scripts that load the models are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/10-production-evals.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(0.075 * 360) == 27 and round(3.92 * math.sqrt(0.58 * 0.42 / 27), 2) == 0.37
    e_nu = 0.560 * 0.4
    assert round(0.7 * e_nu + 0.04 * (1 - e_nu), 3) == 0.188
    e_nu = 0.263 * 0.9
    assert round(e_nu, 3) == 0.237 and round(0.7 * e_nu + 0.04 * (1 - e_nu), 3) == 0.196
    total = (0.1 * 0.026 + 0.075 * 0.010 + 0.25 * -0.018 + 0.3 * 0.036 + 0.2 * -0.042
             + 0.075 * -0.053)
    assert round(total, 4) == -0.0027
    assert round(3.92 * 0.5 / math.sqrt(40 + 9), 2) == 0.28


def test_problem_arithmetic():
    assert round(0.808 - 0.780, 3) == 0.028
    se = 0.0095 / 1.96
    assert round(se, 4) == 0.0048 and round(0.003 / 1.96, 4) == 0.0015
    assert round(7000 * (0.0048 / 0.0015) ** 2, -3) == 72000
    x = (-0.003 + 0.4 * 0.044) / 0.6
    assert round(x, 3) == 0.024 and round(0.9 * 0.024 + 0.1 * -0.044, 3) == 0.017
    assert round(0.156 - 0.270, 3) == -0.114 and round(1 - 0.95**7, 1) == 0.3
    assert "\\approx 70\\,000$" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    out = run("notice.py")
    assert "plural noticed 0.4: B - A retried 0.005 [-0.002, 0.012] p 0.14" in out
    assert "plural noticed 0.9: B - A retried 0.002" in out
    out = run("drift.py")
    assert "day 0 last words 0.10 A 0.523 B 0.519" in out and "day 6 last words 0.40 A 0.469 B 0.473" in out
    assert "day 2 last words 0.20 A 0.510 B 0.484 B - A -0.026 [-0.051, -0.001]" in out
    out = run("bare_names.py")
    assert "1483 texts carry a name; 974 still carry it after scrubbing" in out
    out = run("allocation.py")
    assert "proportional per family [36, 27, 90, 108, 72, 27] overall spread 0.0264 widest family 0.372" in out
    assert "equal per family [60, 60, 60, 60, 60, 60] overall spread 0.0297 widest family 0.253" in out
    assert "Neyman per family [37, 27, 91, 109, 73, 24] overall spread 0.0256" in out
    out = run("loop_gain.py")
    assert "old golden set n 3000 A 0.821 B 0.839 B - A: 0.018 [0.004, 0.031]" in out
    assert "added from traffic n 267 A 0.161 B 0.019 B - A: -0.142 [-0.186, -0.099]" in out
    assert "discordant 1/39" in out
    out = run("production.py")
    assert "offline: B - A: 0.017 [-0.012, 0.045] p 0.251" in out and "reweighted: B - A +0.028" in out
    for line in ("first 300 reviewed: B - A 0.017 [-0.032, 0.065] p 0.5",
                 "first 600 reviewed: B - A 0.033 [-0.001, 0.068] p 0.056",
                 "first 1200 reviewed: B - A 0.010", "first 2400 reviewed: B - A 0.004",
                 "first 7000 reviewed: B - A -0.003 [-0.012, 0.007]",
                 "own wordings, all 2810: B - A -0.044 [-0.057, -0.032]"):
        assert line in out, line
