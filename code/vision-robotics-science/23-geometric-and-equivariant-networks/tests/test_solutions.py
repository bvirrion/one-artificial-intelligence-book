"""The numbers the solutions quote, recomputed by their scripts (all train or load cached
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
    ("rotations.py", ("rotations 1: test error 0.672, change under rotation 0.456",
                      "rotations 4: test error 0.631, change under rotation 0.263",
                      "rotations 24: test error 0.582, change under rotation 0.182",
                      "rotations random: test error 0.588, change under rotation 0.158")),
    ("radial.py", ("distances, radial features : test error 0.040",
                   "distances, squared distance: test error 0.455",
                   "EGNN, squared distance : test error 0.255")),
    ("frames.py", ("as given : test error 0.672, invariance gap 1.8e+01",
                   "canonical frame: test error 0.664, invariance gap 1.3e-05",
                   "frame average : test error 0.630, invariance gap 6.7e-06")),
    ("force_matching.py", ("force weight 0.0: energy error 0.233, force error 0.433 per atom",
                           "force weight 1.0: energy error 0.065, force error 0.074 per atom")),
]


def test_hand_computations():
    assert 8 * 7 // 2 == 28 and 24 - 6 == 18 and 1 + 8 * 3 == 25
    assert "$8 \\times 7 / 2 = 28$" in SOL and "$1 + 8 \\times 3 = 25$" in SOL
    assert f"{0.233 / 0.065:.1f}" == "3.6" and f"{0.433 / 0.074:.1f}" == "5.9"
    slope = math.log10(0.588 / 0.686)
    assert f"{slope:.3f}" == "-0.067"
    assert f"{3 + math.log10(0.040 / 0.686) / slope:.1f}" == "21.4"
    assert round(3 + math.log10(0.233 / 0.686) / slope) == 10
    assert "about $10^{21}$ conformers, a factor of $10^{18}$" in SOL


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
