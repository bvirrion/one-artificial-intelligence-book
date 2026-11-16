"""The numbers the solutions quote, recomputed by their scripts (most run policies or
train one, so they are marked `reference`), and the hand computations."""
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
sys.path.insert(0, str(HERE / "steps"))
import mols  # noqa: E402


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("radius.py", ("radius 0: random 0.205 scaffold 0.228", "radius 1: random 0.162 scaffold 0.200",
                   "radius 2: random 0.162 scaffold 0.208", "radius 3: random 0.167 scaffold 0.213")),
    ("temperature.py", ("temperature 0.7: valid 97.0%, unique 89.0%, novel 87.6%",
                        "temperature 1.3: valid 84.2%, unique 95.7%, novel 88.9%")),
    ("ensemble.py", ("five, mean - spread round 10: judged 0.929, network 0 1.005, exact 1.009",
                     "five, mean - spread round 20: judged 0.930, network 0 1.004, exact 1.008")),
    ("scaffold_size.py", ("1 to 49 : 67 test molecules, error 0.292",
                          "50 to 199 : 1773 test molecules, error 0.141",
                          "200 or more : 160 test molecules, error 0.125")),
    ("bigger_cell.py", ("10 x 10, with wrap: inside 0.003, edge 0.003, corner 0.002",
                        "10 x 10, without wrap: inside 0.016, edge 0.105, corner 0.144")),
]


def test_hand_computations():
    from lab import molgraphs

    assert mols.write(mols.parse("C1=CC=CC=C1")) == "C1=CC=CC=C1"
    assert list(molgraphs.hydrogens(mols.parse("C1=CC=CC=C1"))) == [1] * 6
    assert f"{1024 * (1 - (1023 / 1024) ** 25):.2f}" == "24.71"
    assert 1 - math.prod(1 - i / 1024 for i in range(25)) > 0.25
    assert (700 / 1000, 560 / 700, (560 - 140) / 560) == (0.7, 0.8, 0.75)
    levels = sorted(-2 * math.cos(k * math.pi / 5) for k in range(1, 5))
    assert f"{levels[2] - levels[1]:.3f}" == "1.236"
    assert f"{0.144 / 0.088:.2f}" == "1.64" and f"{0.208 / 0.162:.2f}" == "1.28"
    assert [f"{a - b:.3f}" for a, b in ((0.843, 0.819), (1.044, 1.005), (1.102, 1.060),
                                        (1.111, 0.949), (1.111, 0.925))] == \
        ["0.024", "0.039", "0.042", "0.162", "0.186"]
    assert f"{0.970 * 0.890 * 0.876:.3f}" == "0.756" and f"{0.842 * 0.957 * 0.889:.3f}" == "0.716"
    assert "1\\,024 \\times 0.02413 = 24.71$" in SOL


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
