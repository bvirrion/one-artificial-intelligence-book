"""The numbers the solutions quote, recomputed by their scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("disparity_hand.py", ("d = 14.0 pixels: Z = f b / d = 2.000 m", "d = 10.0 pixels: Z = f b / d = 2.800 m",
                           "d = 3.5 pixels: Z = f b / d = 8.000 m", "d +/- 0.25 gives 1.965 to 2.036 m; rule Z^2 0.25 / (f b) = 0.036 m",
                           "d +/- 0.25 gives 7.467 to 8.615 m; rule Z^2 0.25 / (f b) = 0.571 m")),
    ("chamfer_hand.py", ("averaged: 0.6667 + 0.5000 = 1.1667", "summed: 2 + 1 = 3", "b with a's two other points added: 0.2500")),
    ("si_check.py", ("lambda 0.0: prediction x 0.5, 1, 2: 0.4927, 0.0104, 0.4890",
                     "lambda 0.5: prediction x 0.5, 1, 2: 0.2516, 0.0104, 0.2497",
                     "lambda 1.0: prediction x 0.5, 1, 2: 0.0104, 0.0104, 0.0104")),
    ("window.py", ("window 3: off by more than 1 pixel, lower half 24%, back wall 85%",
                   "window 7: off by more than 1 pixel, lower half 19%, back wall 76%",
                   "window 15: off by more than 1 pixel, lower half 16%, back wall 56%")),
    ("fps_k.py", ("keep 8: random 1.237, farthest point 0.927, ratio 1.33", "keep 16: random 1.016, farthest point 0.664, ratio 1.53",
                  "keep 32: random 0.727, farthest point 0.448, ratio 1.62", "keep 64: random 0.522, farthest point 0.267, ratio 1.96")),
]

SLOW = [
    ("noncritical.py", ("moved into the box: feature changes by up to 1.64 (median), accuracy 0.410",
                        "replaced by critical ones: feature changes by up to 0.0e+00, accuracy 1.000")),
    ("tilt.py", ("upright: accuracy 1.000", "tipped over: accuracy 0.270 (sphere 1.00, cube 0.38, cylinder 0.00, cone 0.00, torus 0.00)")),
    ("weekend.py", ("Z = 2.00 m; with d = 4.0: 2.10 m", "Chamfer 1.1667", "largest difference 0.0e+00",
                    "rooms as built 6.33 m, twice as large 6.33 m; true 5.70 and 11.40 m",
                    "as built: camera at 1.2 m; relative error 0.125 as predicted, 0.023 rescaled by the floor",
                    "twice as large: camera at 2.4 m; relative error 0.440 as predicted, 0.023 rescaled by the floor")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers_with_trained_models(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("2.000\\,m for 14 pixels, 2.800\\,m for 10 and 8.000\\,m for 3.5", "from 1.965 to 2.036\\,m",
                 "7.467 to 8.615\\,m", "rule's 0.571\\,m", "$2/3 + 1/2 = 1.1667$", "$2 + 1 = 3$", "$0 + 1/4 = 0.2500$",
                 "0.4927, 0.0104 and 0.4890", "0.2516, 0.0104 and 0.2497", "0.0104 all three times",
                 "window 3, 24 and 85\\,\\%; window 7, 19 and 76\\,\\%; window 15, 16 and 56\\,\\%",
                 "1.237 against 0.927, a ratio of 1.33", "1.016 against 0.664, 1.53", "0.727 against 0.448, 1.62",
                 "0.522 against 0.267, 1.96", "by 1.64 in the median", "falls from 1.000 to 0.410",
                 "the sphere 1.00, the cube 0.38", "0.270 overall", "= 2.00$\\,m; with $d = 4.0$, 2.10\\,m", "$1/2 + 2/3 = 1.1667$",
                 "is 6.33\\,m on both sets", "from 0.125 as predicted to 0.023", "from 0.440 to 0.023"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(2 ** 2 * 0.25 / 28, 3) == 0.036 and round(8 ** 2 * 0.25 / 28, 3) == 0.571
    assert round(8.0 - 7.467, 3) == 0.533 and round(8.615 - 8.0, 3) == 0.615
    assert round(8 ** 2 * 0.1 / 8.4, 2) == 0.76 and round(8.4 / 8, 2) == 1.05
    assert round(0.448 / 2 ** 0.5, 3) == 0.317 and round(140 * 0.06 / 4.2, 2) == 2.0
