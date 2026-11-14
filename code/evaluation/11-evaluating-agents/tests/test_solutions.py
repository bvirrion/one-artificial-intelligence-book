"""Every numerical answer in the solutions file, recomputed. Scripts that load the model are
`reference`."""
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/11-evaluating-agents.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert 1 - comb(2, 2) / comb(5, 2) == 0.9 and comb(3, 2) / comb(5, 2) == 0.3
    assert round(34 / 90, 3) == 0.378 and round(36 / 90, 3) == 0.400
    assert round(2 / 90, 3) == 0.022 and round(31 / 90, 3) == 0.344 and round(1 / 90, 3) == 0.011
    assert "$31/90 = 0.344$" in SOL


def test_problem_arithmetic():
    assert round(2 * (0.037**2 + 0.0285**2) ** 0.5, 3) == 0.093
    assert round(-0.068 - -0.132, 3) == 0.064
    assert round(170.5 / 101.9, 2) == 1.67 and round(101.9 / 170.5, 2) == 0.60
    assert round(170.5 / 98.1 - 1, 2) == 0.74
    assert round(0.747 - 0.533, 3) == 0.214 and round(0.847 - 0.833, 3) == 0.014


@pytest.mark.reference
def test_cached_scripts():
    out = run("report_card.py")
    for line in ("6 rule 0.818 [0.781, 0.855] 0.400 98.1", "6 careful 0.918 [0.889, 0.946] 0.689 170.5",
                 "3 careful 0.529 [0.444, 0.614] 0.256 119.1",
                 "6 steps: rule - careful, paired by task: -0.100 [-0.132, -0.068]",
                 "4 steps: rule - careful, paired by task: -0.009 [-0.038, +0.020]",
                 "3 steps: model, greedy - rule, paired by task: -0.162 [-0.268, -0.057]",
                 "five runs all right, 3 steps -> model, greedy 0.656 at 101.9"):
        assert line in out, line
    out = run("verifier.py")
    for line in ("rule 2 0.967 115.0", "careful 1 0.900 165.7", "model 3 0.678 188.7",
                 "model, greedy 3 0.656 176.2"):
        assert line in out, line
    out = run("loose_grader.py")
    assert "model 0.973 0.747 0.367" in out and "rule 1.000 0.847 0.747" in out
    out = run("temperature.py")
    assert "0.3 0.638 0.700 0.533 0.167" in out and "1.0 0.418 0.622 0.144 0.478" in out


@pytest.mark.reference
def test_scripted_exercises():
    out = run("slip.py")
    assert "0.05 0.942 0.767 0.743" in out and "0.3 0.664 0.133 0.130" in out
    out = run("order_check.py")
    assert "shared desk, oracle score in three orders 0.022 0.011 0.011 tasks flagged 4 of 90" in out
    assert "fresh desks, careful score in three orders 0.900 0.900 0.900 tasks flagged 0 of 90" in out
