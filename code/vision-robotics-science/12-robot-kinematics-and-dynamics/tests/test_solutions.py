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


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("elbows.py", ("elbow down: 181 starts, q = (6.1, 90.7) deg", "elbow up: 167 starts, q = (83.9, -90.7) deg",
                   "not converged in 20 steps: 52")),
    ("damping_sweep.py", ("lambda 0.005: fastest joint 12,602 deg/s, lag 0.0 mm", "lambda 0.020: fastest joint 554 deg/s, lag 0.3 mm",
                          "lambda 0.030: fastest joint 384 deg/s, lag 0.6 mm", "lambda 0.100: fastest joint 147 deg/s, lag 5.9 mm",
                          "lambda 0.300: fastest joint 74 deg/s, lag 34.4 mm", "smallest damping under 180 deg/s: 0.1")),
    ("joint_limit.py", ("pseudo-inverse alone: joint 3 reaches 65.9 deg; hand off the line by at most 0.00 mm",
                        "with the null-space push: joint 3 reaches 34.3 deg; hand off the line by at most 0.02 mm")),
    ("spatial.py", ("hand at q = (30, 40, -70) deg: [1.2634 0.7294 0.2428] m", "largest gap 1.2e-10",
                    "ordinary: hand (1.263, 0.729, 0.243), singular values [1.6158 1.4589 0.4653]",
                    "stretched out: hand (1.465, 0.846, 0.616), singular values [1.9698 1.6914 0. ]",
                    "singular values [1.6286 0.4576 0. ]")),
    ("weekend.py", ("J at q = (0, 90) deg: [[-0.8, -0.8], [1.0, 0.0]]", "J at q = (30, 60) deg: [[-1.3, -0.8], [0.866, 0.0]]",
                    "J at q = (0, 10) deg: [[-0.1389, -0.1389], [1.7878, 0.7878]]",
                    "line ends 0.5 cm from the edge of the workspace (x = 1.7550 m)",
                    "x = 0.30 m: fastest joint 41.1 deg/s", "x = 0.80 m: fastest joint 33.7 deg/s", "x = 1.30 m: fastest joint 47.0 deg/s",
                    "x = 1.60 m: fastest joint 77.7 deg/s", "x = 1.70 m: fastest joint 128.8 deg/s", "x = 1.75 m: fastest joint 424.9 deg/s",
                    "over 180 deg/s from x = 1.727 m",
                    "three links: fastest joint 454.5 deg/s, at x = 1.750 m; over 180 deg/s from x = 1.714 m",
                    "d = 10.0 cm: sigma_min 0.2651, law 106.5 deg/s, norm 106.5 deg/s, norm x sqrt(d) 33.67",
                    "d = 3.0 cm: sigma_min 0.1467", "norm x sqrt(d) 33.19", "d = 1.0 cm: sigma_min 0.0849", "norm x sqrt(d) 33.01",
                    "d = 0.3 cm: sigma_min 0.0466", "norm x sqrt(d) 32.92", "d = 0.1 cm: sigma_min 0.0269", "norm x sqrt(d) 32.88")),
]

SLOW = [
    ("runge_kutta.py", ("gentle swing, 10 ms: semi-implicit +2.0e-02 J (worst 2.8e-02); rk4 -3.3e-08 J (worst 3.4e-08)",
                        "gentle swing, 1 ms: semi-implicit +2.0e-03 J (worst 2.8e-03); rk4 -6.4e-13 J (worst 9.3e-13)",
                        "violent tumble, 10 ms: semi-implicit -1.3e+01 J (worst 1.3e+01); rk4 -2.2e-02 J (worst 2.2e-02)",
                        "violent tumble, 1 ms: semi-implicit -2.9e+00 J (worst 2.9e+00); rk4 -2.3e-07 J (worst 5.2e-07)")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers_slow(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("181 starts end at the elbow-down solution, $q = (6.1, 90.7)$ degrees, 167 at the elbow-up one, $(83.9, -90.7)$, and 52 do not converge",
                 "the fastest joint falls from 12\\,602\\,deg/s at $\\lambda = 0.005$ to 1\\,072, 554, 384, 249, 147, 94 and 74\\,deg/s",
                 "the lag grows from 0.0 to 0.1, 0.3, 0.6, 1.6, 5.9, 18.9 and 34.4\\,mm", "costs 5.9\\,mm of lag",
                 "joint 3 reaches 65.9 degrees", "it never exceeds 34.3 degrees", "at most 0.02\\,mm",
                 "$2.8 \\times 10^{-2}$\\,J for semi-implicit Euler and $3.4 \\times 10^{-8}$ for Runge--Kutta",
                 "$2.8 \\times 10^{-3}$ and $9.3 \\times 10^{-13}$", "13\\,J and $2.2 \\times 10^{-2}$", "2.9\\,J and $5.2 \\times 10^{-7}$",
                 "a factor of about 80\\,000 on the gentle swing and 130 on the tumble",
                 "the hand is at $(1.2634, 0.7294, 0.2428)$\\,m", "to $1.2 \\times 10^{-10}$", "$(1.6158, 1.4589, 0.4653)$",
                 "$(1.9698, 1.6914, 0)$", "$(1.6286, 0.4576, 0)$",
                 "41.1, 33.7, 47.0, 77.7, 128.8 and 424.9\\,deg/s", "$x = \\sqrt{1.8^2 - 0.4^2} = 1.7550$\\,m",
                 "passes 180\\,deg/s at $x = 1.727$\\,m", "the last 2.3\\,cm", "reaches 454.5\\,deg/s", "passes 180 from $x = 1.714$\\,m",
                 "33.67, 33.19, 33.01, 32.92 and 32.88", "0.2651, 0.1467, 0.0849, 0.0466 and 0.0269"):
        assert text in SOL, text


def test_hand_numbers():
    c, s = math.cos, math.sin
    r = math.radians
    x = 0.7 * c(r(30)) + 0.5 * c(r(75)) + 0.3 * c(r(15))
    y = 0.7 * s(r(30)) + 0.5 * s(r(75)) + 0.3 * s(r(15))
    assert (round(x, 4), round(y, 4)) == (1.0254, 0.9106)
    assert [round(v, 4) for v in (0.7 * c(r(30)), 0.5 * c(r(75)), 0.3 * c(r(15)))] == [0.6062, 0.1294, 0.2898]
    assert [round(v, 4) for v in (0.5 * s(r(75)) / 0.5, 0.3 * s(r(15)))] == [0.9659, 0.0776] and round(0.5 * s(r(75)), 4) == 0.483
    assert [round(0.8 * s(r(a)), 4) for a in (45, 20, 179, 60, 10)] == [0.5657, 0.2736, 0.014, 0.6928, 0.1389]
    assert round((0.81 + 0.81 - 1.0 - 0.64) / 1.6, 4) == -0.0125 and round(math.degrees(math.acos(-0.0125)), 1) == 90.7
    assert round(9.81 * (0.5 + 0.8 + 0.32), 2) == 15.89 and round(9.81 * 0.32, 2) == 3.14
    assert round(math.degrees(math.acos(12 / 15.89)), 1) == 41.0
    assert round(c(r(40)) + 0.8 * c(r(30)), 4) == 1.4589 and round(s(r(40)) - 0.8 * s(r(30)), 4) == 0.2428
    xe, sig = math.sqrt(1.8**2 - 0.4**2), math.sqrt(1.8**2 + 0.8**2)
    k = 0.5 * sig * math.sqrt(xe) / (1.8 * math.sqrt(1.6))
    assert round(sig, 3) == 1.970 and round(math.sqrt(xe), 3) == 1.325 and round(math.sqrt(1.6), 3) == 1.265
    assert round(k, 3) == 0.573 and round(math.degrees(k), 1) == 32.8 and round(1.755 - 1.727, 3) == 0.028
    for text in ("0.6062 + 0.1294 + 0.2898 = 1.0254$\\,m", "0.3500 + 0.4830 + 0.0776 = 0.9106$\\,m",
                 "$0.8 \\sin 45^\\circ = 0.5657$, $0.8 \\sin 20^\\circ = 0.2736$, $0.8 \\sin 179^\\circ = 0.0140$",
                 "$\\cos q_2 = (0.9^2 + 0.9^2 - 1.0^2 - 0.8^2) / (2 \\times 0.8) = -0.0125$",
                 "$9.81 \\times (0.5 + 0.8 + 0.32) = 15.89$\\,N\\,m", "$9.81 \\times 0.32 = 3.14$\\,N\\,m",
                 "$a = \\arccos(12 / 15.89) = 41.0$ degrees", "0.8, 0.6928 and 0.1389", "= 1.4589$",
                 "0.5 \\times 1.970 \\times 1.325 / (1.8 \\times 1.265) \\cdot d^{-1/2} = 0.573\\,d^{-1/2}$", "$32.8\\,d^{-1/2}$\\,deg/s"):
        assert text in SOL, text
