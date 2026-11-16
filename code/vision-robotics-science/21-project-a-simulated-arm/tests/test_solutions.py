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
import acceptance  # noqa: E402


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("boost.py", ("decisions with a boost above 0.01 m/s: 36; largest boost 0.046 m/s",
                  "final distance 13.7 mm, success True")),
    ("paired.py", ("difference +0.55; paired +0.45 to +0.65, unpaired +0.45 to +0.64",
                   "starts where they differ: 55 of 100")),
    ("shift_sweep.py", ("camera fixed : 0.5 cm 49 1.0 cm 49 2.0 cm 43",
                        "camera randomised, 3 cm: 0.5 cm 3 1.0 cm 3 2.0 cm 3")),
    ("weekend.py", ("policy nominal 0.45 heavier 0.96 friction 1.00 noise 0.91 camera 0.96",
                    "randomised nominal 0.03 heavier 1.00 friction 1.33 noise 1.33 camera 1.00")),
    ("relabel.py", ("driven by the controller: 1540 decisions touching the block from behind; "
                    "labelled a push 78%",
                    "driven by the policy : 2157 decisions touching the block from behind; "
                    "labelled a push 59%")),
    ("train_steps.py", ("4000 steps: loss 0.124, 16 of 100", "12000 steps: loss 0.096, 45 of 100")),
    ("overshoot.py", ("nominal : 45 on the mark, 24 past it (median 4.9 cm), 31 short of it, 3 never",
                      "friction : 45 on the mark, 9 past it (median 2.8 cm), 46 short of it, 2 never",
                      "randomised: 3 on the mark, 17 past it (median 22.9 cm), 80 short of it, 22")),
]


def test_hand_computations():
    for k, lo, hi in ((100, 0.963, 1.0), (45, 0.356, 0.548), (43, 0.337, 0.528),
                      (88, 0.802, 0.930), (94, 0.875, 0.972)):
        a, b = acceptance.wilson(k, 100)
        assert (round(a, 3), round(b, 3)) == (lo, hi), k
    assert math.ceil(99 * 1.96 ** 2) == 381 and "381 starts in a row" in SOL
    assert "the boost adds 0.70\\,N" in SOL
    assert round(1.5 * 1.47 - 1.47, 2) == 0.74 and "0.74\\,N more" in SOL
    assert 1.3 / 64 * 100 > 2.0


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
