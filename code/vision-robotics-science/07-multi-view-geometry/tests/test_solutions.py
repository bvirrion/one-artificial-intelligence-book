"""The numbers the solutions quote, recomputed by their scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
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
    ("epipole.py", ("e2: the other camera's centre, depth +0.042 m, seen (-5680, 240.0)",
                    "e1: the other camera's centre, depth +0.000 m, seen at infinity",
                    "distance of e2 to the 50 epipolar lines: 1.1e-13 pixels at most")),
    ("ransac_table.py", ("s = 5: inliers 90/80/70/50 %: N = [6, 12, 26, 146]", "s = 7: inliers 90/80/70/50 %: N = [8, 20, 54, 588]",
                         "s = 8: inliers 90/80/70/50 %: N = [9, 26, 78, 1177]")),
    ("singular.py", ("singular values [1.0, 1.0, 0.0]; unit norm [0.7071, 0.7071, 0.0]", "skew(t) alone: [1.0, 1.0, 0.0]")),
    ("cheirality.py", ("pose 0: in front of camera 1 100%, of camera 2 100%", "pose 1: in front of camera 1 0%, of camera 2 0%",
                       "pose 2: in front of camera 1 60%, of camera 2 40%", "pose 3: in front of camera 1 40%, of camera 2 60%")),
    ("condition.py", ("raw pixels: 2.7e+05", "centred only: 3.0e+04", "centred and scaled (Hartley): 5.9e+01")),
    ("rotdrift.py", ("shared pixels: rotation off at views 2-5 by [0.56, 0.61, 0.55, 0.47] degrees",
                     "fresh noise per pair: rotation off at views 2-5 by [0.46, 0.58, 0.81, 0.85] degrees")),
    ("gauge.py", ("174 parameters; the three smallest singular values of the Jacobian, over the largest: 1.5e-03 4.7e-04 3.0e-10",
                  "cost 41.0575; with every point and translation doubled 41.0575")),
    ("weekend.py", ("Part I: F = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]",
                    "line of (400, 120), scaled to 1 on v: [0.0, 1.0, -120.0]",
                    "Part II: 30% outliers, samples of 8: 78 draws", "Part II: 30% outliers, samples of 5: 26 draws",
                    "baseline 0.5 m, points 17-19 m away: depth error (rms) 0.84 m; rule 0.92 m",
                    "baseline 1.0 m, points 17-19 m away: depth error (rms) 0.42 m; rule 0.46 m",
                    "baseline 2.0 m, points 17-19 m away: depth error (rms) 0.21 m; rule 0.23 m",
                    "baseline 4.0 m, points 17-19 m away: depth error (rms) 0.11 m; rule 0.11 m",
                    "known length 1.99 m; baseline found 1.83 m (true 2.00); other lengths off by 6% (median), 10% (90th)",
                    "known length 9.00 m; baseline found 1.97 m (true 2.00); other lengths off by 3% (median), 9% (90th)")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("$(-5\\,680, 240.0)$", "$+0.042$\\,m", "$1.1 \\times 10^{-13}$", "6, 12, 26 and 146", "8, 20, 54 and 588",
                 "9, 26, 78 and 1\\,177", "$1/\\sqrt 2 = 0.7071$", "60 and 40\\,\\%", "$2.7 \\times 10^5$", "$3.0 \\times 10^4$",
                 "and 59 with", "0.56, 0.61, 0.55 and 0.47", "0.46, 0.58, 0.81 and 0.85", "$3.0 \\times 10^{-10}$", "41.0575",
                 "0.84 against 0.92", "0.42 against 0.46", "0.21 against 0.23", "0.11 against 0.11", "1.83\\,m", "1.97\\,m",
                 "6\\,\\% in the median and 10\\,\\%", "off by 3 and 9\\,\\%", "78 draws for samples of 8, 26 for samples of 5"):
        assert text in SOL, text


def test_hand_numbers():
    assert 1177 - 588 == 589 and 1177 - 146 == 1031 and round(0.5 ** 5 / 0.5 ** 8) == 8
    assert round(3.0e4 / 59, -1) == 510 and 500 * 2 / 25 == 40
    assert round(np.log(0.01) / np.log(1 - 0.4 ** 5), -1) == 450
    assert round(np.log(0.01) / np.log(1 - 0.4 ** 8), -3) == 7000
