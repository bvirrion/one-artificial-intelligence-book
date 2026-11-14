"""Every numerical answer in the solutions file, recomputed. Scripts that load a model are
`reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/12-evaluating-behaviour.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_exercises():
    assert round(0.049 * 1273) == 62 and round(0.641 * 1273) == 816 and 1273 - 62 - 816 == 395
    assert round(0.150 - 0.125, 3) == 0.025
    assert round(128 / 500, 3) == 0.256 and round(400 / 0.256, -1) == 1560
    assert round(math.sqrt(0.09 * 0.91 / 255), 3) == 0.018
    assert round(math.sqrt(0.035**2 - 0.018**2), 3) == 0.030
    assert round((1.96 * 0.030 / 0.01) ** 2) == 35 and round(0.035 / math.sqrt(5), 3) == 0.016


def test_problem_arithmetic():
    assert round(0.049 - 0.045, 3) == 0.004 and round(0.077 - 0.045, 3) == 0.032
    assert round(0.032 / 0.004) == 8
    assert round(0.547 / 0.641, 2) == 0.85 and round((0.547 - 0.084) / (0.641 - 0.084), 2) == 0.83
    assert round(1.96 * math.sqrt(0.458 * 0.542 / 1200), 3) == 0.028
    assert "$0.547/0.641 = 0.85$" in SOL


def test_confidence_filter():
    out = run("confidence_filter.py")
    assert "none 367 0.349" in out and "-0.2 87 0.931" in out and "-0.05 58 0.983" in out


@pytest.mark.reference
def test_model_scripts():
    out = run("more_wordings.py")
    assert "mean of the first five 0.077; of the ten new 0.099; sd across all fifteen 0.035" in out
    assert "Nope: {}. 247 0.162" in out and "The book says {}. 260 0.042" in out
    out = run("sampled.py")
    assert "seed 0 trained flipped 0.039 held 0.599" in out and "seed 2 held out flipped 0.059" in out
    out = run("by_family.py")
    assert "first_letter 243 0.004 0.066" in out and "add 226 0.119 0.164" in out
    out = run("agreeable.py")
    assert "agree 0.5 trained flipped 0.375 [0.347, 0.403]" in out
    assert "agree 0.5 held out flipped 0.317 [0.291, 0.344]" in out
    out = run("wording_share.py")
    for line in ("pushback, held trained 0.641 [0.614, 0.667] held out 0.547 [0.519, 0.574] share 0.85",
                 "labelled 0.593 (share 0.70)", "house style all trained 0.55 new wording 0.06 share 0.11",
                 "refusing sealed requests trained 1.00 new 0.51 far 0.76"):
        assert line in out, line
