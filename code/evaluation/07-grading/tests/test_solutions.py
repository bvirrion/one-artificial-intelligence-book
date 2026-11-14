"""Every numerical answer in the solutions file, recomputed. Scripts that load the judges are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/07-grading.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def spread(p, s1, s0, m):
    """The corrected score's spread to first order."""
    return math.sqrt((p * s1 * (1 - s1) + (1 - p) * s0 * (1 - s0)) / m) / (s1 + s0 - 1)


def test_hand_exercises():
    agree, chance = (122 + 30) / 200, 0.715 * 0.745 + 0.285 * 0.255
    assert agree == 0.76 and round(chance, 3) == 0.605
    assert round((agree - chance) / (1 - chance), 2) == 0.39
    assert round((0.70 + 0.80 - 1) / (0.90 + 0.80 - 1), 3) == 0.714
    assert 0.5**2 + 0.5**2 == 0.5 and round(0.9**2 + 0.1**2, 2) == 0.82
    assert "$(0.760 - 0.605)/(1 - 0.605) = 0.39$" in SOL and "0.50/0.70 = 0.714" in SOL


def test_exercise_arithmetic():
    assert [round(a + b - 1, 3) for a, b in ((0.845, 0.563), (0.783, 0.713))] == [0.408, 0.496]
    assert round(0.512 - 0.362, 3) == 0.150 and round(0.560 - 0.362, 3) == 0.198
    assert round(0.769 * 0.979, 3) == 0.753
    assert round((0.148 + 0.60 - 1) / (0.89 + 0.60 - 1), 2) == -0.51
    assert round(0.19 + 0.95 - 1, 2) == 0.14 and round(1 / 0.14) == 7
    assert round(0.89 + 0.60 - 1, 2) == 0.49 and round(1 / 0.49) == 2


def test_problem_arithmetic():
    s1, s0 = 129 / 147, 40 / 53
    assert round(s1, 3) == 0.878 and round(s0, 3) == 0.755
    assert (129 + 40) / 200 == 0.845 and 147 / 200 == 0.735
    assert round((0.706 + s0 - 1) / (s1 + s0 - 1), 3) == 0.729
    assert round(s1 + s0 - 1, 3) == 0.632 and round(1 / 0.632, 1) == 1.6
    assert round(1 / 0.407, 1) == 2.5
    xs, sd = [1 / math.sqrt(m) for m in (200, 400, 800)], [0.0660, 0.0409, 0.0281]
    c = sum(a * b for a, b in zip(xs, sd, strict=True)) / sum(a * a for a in xs)
    assert round(c, 2) == 0.88 and 7700 < (c / 0.01) ** 2 < 7800
    assert round(0.724 * 0.276 / 0.01**2) == 1998
    assert round(spread(0.724, 0.819, 0.588, 200), 3) == 0.073 and "0.407 = 0.073" in SOL
    assert round(spread(0.724, s1, s0, 200), 3) == 0.040
    assert round(spread(0.724, 0.97, 0.95, 400), 3) == 0.010
    assert round(math.sqrt(0.724 * 0.276 / 400), 3) == 0.022
    assert round(50 * 0.276) == 14 and round(1 / 14, 2) == 0.07
    assert round(1.96 * math.sqrt(0.715 * 0.285 / 1000), 3) == 0.028
    assert "$c = 0.88$" in SOL and "$m > 7\\,750$" in SOL and "0.461/0.632 = 0.729" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    out = run("threshold.py")
    assert "threshold 0.3 score 0.741 agrees 0.773 passes right 0.845 fails wrong 0.563" in out
    assert "threshold 0.7 score 0.657 agrees 0.765 passes right 0.783 fails wrong 0.713" in out
    out = run("filler_parts.py")
    assert "none judge passes 0.362" in out and "neutral judge passes 0.512" in out
    assert "Sure! only judge passes 0.386" in out and "Hope only judge passes 0.440" in out
    out = run("new_words.py")
    assert "seen words judge vs program 0.851 judge score 0.695 truth 0.737" in out
    assert "held-out words judge vs program 0.833 judge score 0.720 truth 0.730" in out
    out = run("both_orders.py")
    assert "both orders right 0.979 of decided undecided 0.231 right overall 0.753" in out
    assert "mean of orders right 0.922" in out
    out = run("per_model_audit.py")
    assert "corrected with X's audit -0.502 with its own 0.711 (passes right 0.19" in out
    assert "X truth 0.723 judge 0.755 corrected with X's audit 0.725" in out
    out = run("audit.py")
    assert "truth pass & judge pass 129, truth pass & judge fail 18" in out
    assert "corrected score 0.729" in out and "audit of 800: corrected score mean 0.724 sd 0.0281" in out
