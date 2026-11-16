"""The numbers the solutions quote, recomputed by their scripts (which roll out cached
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
    ("kinds.py", ("deterministic round 0: probe R^2 cos 0.94 sin 0.95 speed 0.90; 99% of the "
                  "variance in 10 of 16 directions",
                  "stochastic round 1: probe R^2 cos 0.99 sin 0.96 speed 0.94; 99% of the variance "
                  "in 9 of 16 directions",
                  "variance round 0: probe R^2 cos 0.99 sin 0.98 speed 0.09; 99% of the variance in "
                  "5 of 16 directions")),
    ("horizon.py", ("horizon 3: error 3 steps ahead 0.0109, swing-up return -748.9",
                    "horizon 15: error 15 steps ahead 0.0388, swing-up return -369.1",
                    "horizon 40: error 40 steps ahead 0.0656, swing-up return -375.1")),
    ("candidates.py", ("20 candidates: real return -80.3, promised minus real +0.1",
                       "200 candidates: real return -78.6, promised minus real +0.8",
                       "1000 candidates: real return -78.6, promised minus real +0.8")),
    ("cost.py", ("planner: 15,000 transition steps a decision",
                 "actor's training: 120 s; 2,880,000 imagined steps")),
]


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_computations():
    encoder = 16 * 16 * 32 * 2 * 16 + 8 * 8 * 64 * 32 * 16 + 4 * 4 * 64 * 64 * 16 + 1024 * 256
    decoder = 257 * 1024 + 16 * 64 * 64 * 16 + 64 * 64 * 32 * 16 + 256 * 32 * 16
    latent = 3 * 128 * (17 + 128) + 128 * 32
    assert (round(encoder / 1e6, 1), round(decoder / 1e6, 1)) == (3.7, 3.5)
    assert round((encoder + decoder) / 1e6, 1) == 7.2 and round(latent, -3) == 60000
    assert round((encoder + decoder) / (latent + 1100), -1) == 120
    assert 200 * 15 * 5 == 15000 and round(2 * math.sqrt(60)) == 15 and round(2 * 1.05 ** 59) == 36
    assert [round(x / 0.0069, 1) for x in (0.0170, 0.0283, 0.0481)] == [2.5, 4.1, 7.0]
    assert [round(math.sqrt(k), 1) for k in (5, 10, 20)] == [2.2, 3.2, 4.5]
    assert [round(1.05 ** (k - 1), 1) for k in (5, 10, 20)] == [1.2, 1.6, 2.5]
    assert round(120 / (0.0476 - 0.00049), -2) == 2500 and 2_880_000 // 15_000 == 192
    assert round(0.0269 / 0.0028, 1) == 9.6


def test_quoted_in_the_solutions():
    for text in ("$-748.9$ with 3 steps, $-720.7$ with 5, $-410.3$ with 10, $-369.1$ with 15, "
                 "$-386.8$ with 25 and $-375.1$ with 40",
                 "real returns of $-80.3$, $-78.6$ and $-78.6$ with 20, 200 and 1\\,000 candidates, "
                 "and mean gaps between promised and real of $+0.1$, $+0.8$ and $+0.8$",
                 "47.6\\,ms a decision for the planner", "0.49\\,ms for the actor",
                 "\\texttt{variance} 0.99, 0.98, 0.09 in 5", "$2\\,\\text{mm} \\times \\sqrt{60} \\approx 15$\\,mm",
                 "ratios of 2.5, 4.1 and 7.0", "a factor of 9.6"):
        assert text in SOL, text
