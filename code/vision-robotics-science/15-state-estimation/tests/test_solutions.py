"""The numbers the solutions quote, recomputed by their scripts."""
import math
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
TEX = " ".join((HERE.parents[2] / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("grid_resolution.py", ("cells of 2 cm ( 3750): rms error 0.128 m; largest gap to the Kalman mean 0.000 m",
                            "cells of 10 cm ( 750): rms error 0.134 m; largest gap to the Kalman mean 0.165 m",
                            "cells of 25 cm ( 300): rms error 0.739 m; largest gap to the Kalman mean 1.276 m",
                            "cells of 50 cm ( 150): rms error 2.069 m; largest gap to the Kalman mean 2.987 m")),
    ("gating.py", ("gate None: rms error 0.192 m; 0 readings rejected, 1186 glitches in all",
                   "gate 6.63: rms error 0.122 m; 1747 readings rejected, 1186 glitches in all")),
    ("particle_count.py", ("30 particles: right side at 15 s in 23 of 50 drives", "100 particles: right side at 15 s in 30 of 50 drives",
                           "300 particles: right side at 15 s in 47 of 50 drives", "1000 particles: right side at 15 s in 50 of 50 drives",
                           "3000 particles: right side at 15 s in 50 of 50 drives")),
    ("adaptive_q.py", ("tuned scale 2.03: mean NIS on new drives 0.999, 95 % coverage 94.5%", "untuned (scale 1): coverage 85.4%")),
    ("weekend.py", ("part 1: before the fix at 60 s, sd 0.4696 m; gain 0.4687; after it, sd 0.3423 m",
                    "part 2: at entry sd 0.342 m, speed sd 0.1648 m/s; after 30 s the filter's sd 10.805 m, the law 10.805 m",
                    "part 2: the cube term alone 9.487 m; measured rms error over 400 drives 10.907 m",
                    "a fix 3 m off at 50 s: NIS above 3.84 in 99.5% of drives (no outlier: 4.8%)",
                    "a fix 3 m off first fix after the tunnel: NIS above 3.84 in 5.5% of drives (no outlier: 4.5%)",
                    "part 4: with wheel odometry (0.05 m/s at 10 Hz), sd after the tunnel 0.125 m; measured 0.128 m")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("with cells of 2\\,cm the grid's means equal the Kalman filter's to the printed 0.000\\,m and the error is 0.128\\,m; with 10\\,cm, 0.134\\,m and a gap of up to 0.165\\,m; with 25\\,cm, 0.739\\,m and 1.276\\,m; with 50\\,cm, 2.069\\,m and 2.987\\,m",
                 "without a gate the error is 0.192\\,m; with it, 0.122\\,m", "The gate rejected 1\\,747 readings for 1\\,186 glitches",
                 "the other 561 are good readings", "23 of 50 drives with 30 particles, 30 with 100, 47 with 300, and all 50 with 1\\,000 and 3\\,000",
                 "gives a scale of 2.03", "the mean NIS is 0.999 and the coverage 94.5\\,\\%, against 85.4\\,\\%",
                 "the values \\texttt{weekend.py} prints", "standard deviation of 0.342\\,m and the speed 0.1648\\,m/s",
                 "a standard deviation of 9.487\\,m alone", "The total is $10.805^2$\\,m$^2$", "is 10.907\\,m",
                 "flagged in 99.5\\,\\% of drives", "flags 5.5\\,\\% of drives, barely more than its 4.5\\,\\%",
                 "a standard deviation of 0.125\\,m after the tunnel, 0.128\\,m measured"):
        assert text in SOL, text
    assert "0.4696\\,m" in TEX


def test_hand_numbers():
    q, r = 0.0009, 0.25
    prior = (q + math.sqrt(q * q + 4 * q * r)) / 2
    gain = prior / (prior + r)
    assert round(math.sqrt(q * q + 4 * q * r), 6) == 0.030013 and round(prior, 6) == 0.015457
    assert round(gain, 4) == 0.0582 and round((1 - gain) * prior, 6) == 0.014557 and round(math.sqrt((1 - gain) * prior), 3) == 0.121
    a, b = 1.079**2, 0.517**2
    assert round(b / (a + b), 3) == 0.187 and round(math.sqrt(a * b / (a + b)), 3) == 0.466
    assert round(25 / 0.26) == 96 and 1747 - 1186 == 561 and 600 * 100 - 1186 == 58814
    k = 0.4696**2 / (0.4696**2 + 0.25)
    assert round(0.4696**2, 5) == 0.22052 and round(k, 4) == 0.4687 and round(math.sqrt(k * 0.25), 4) == 0.3423
    assert round(900 * 0.1648**2, 1) == 24.4 and round(0.01 * 27000 / 3, 1) == 90.0 and round(10.8 / math.sqrt(800), 1) == 0.4
    assert round(math.sqrt(0.4696**2 + 0.25), 3) == 0.686 and round(3 / 0.686, 1) == 4.4 and round((3 / 0.686) ** 2) == 19
    assert round(2**1.5, 2) == 2.83 and round(0.4687 / 0.0582) == 8 and round(0.3 * 20) == 6
    for text in ("$\\sqrt{0.00090081} = 0.030013$ and $P = 0.015457$", "is $P / (P + r) = 0.015457 / 0.265457 = 0.0582$", "$(1 - K) P = 0.014557$",
                 "$w = 0.2673 / 1.4315 = 0.187$", "$\\sqrt{1.1642 \\times 0.2673 / 1.4315} = 0.466$\\,m", "NIS near $25 / 0.26 = 96$",
                 "$K = 0.4696^2 / (0.4696^2 + 0.25) = 0.22052 / 0.47052 = 0.4687$", "\\sqrt{0.4687 \\times 0.25} = 0.3423$\\,m",
                 "$T^2 P_{vv} = 900 \\times 0.1648^2 = 24.4$\\,m$^2$", "$q T^3 / 3 = 0.01 \\times 27\\,000 / 3 = 90.0$\\,m$^2$",
                 "$\\sqrt{0.4696^2 + 0.25} = 0.686$\\,m", "4.4 standard deviations away, a NIS near 19", "eight times larger",
                 "almost three times the error", "which at 20\\,m/s is 6\\,m"):
        assert text in SOL, text
