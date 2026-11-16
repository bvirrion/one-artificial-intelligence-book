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
    ("back_calculation.py", ("plain: overshoot 100.7 %, settles in 16.00 s", "clamped: overshoot 1.7 %, settles in 4.07 s",
                             "kaw 1: overshoot 2.1 %, settles in 5.20 s", "kaw 5: overshoot 0.0 %, settles in 5.56 s",
                             "kaw 20: overshoot 0.0 %, settles in 5.60 s")),
    ("riccati_check.py", ("pendulum: 72 iterations, largest relative gap to SciPy 2.2e-10; x0'Px0 0.0774, simulated 0.0774",
                          "closed-loop spectral radius 0.8537",
                          "cart-pole: 402 iterations, largest relative gap to SciPy 1.1e-09; x0'Px0 13.1873, simulated 13.1873",
                          "closed-loop spectral radius 0.9735")),
    ("region_weights.py", ("R = 0.01: K = [-8.59, -10.77, -71.74, -17.36]; 48.2% of the grid caught, at rest up to 29 deg",
                           "R = 0.10: K = [-2.84, -4.27, -40.48, -10.15]; 53.7% of the grid caught, at rest up to 33 deg",
                           "R = 1.00: K = [-0.91, -1.9, -29.54, -7.49]; 49.3% of the grid caught, at rest up to 30 deg",
                           "R = 10.00: K = [-0.29, -0.93, -25.19, -6.38]; 38.6% of the grid caught, at rest up to 23 deg")),
    ("ct_integral.py", ("Ki 0.0: off the line by up to 33.2 mm, ends 34.0 mm from B",
                        "Ki 100.0: off the line by up to 21.2 mm, ends 19.6 mm from B",
                        "Ki 300.0: off the line by up to 18.2 mm, ends 7.6 mm from B",
                        "Ki 1000.0: off the line by up to 14.2 mm, ends 3.4 mm from B")),
    ("finite_horizon.py", ("infinite horizon: K = [19.693, 5.263], cost from 10 deg 0.2237", "N = 1: K_0 = [0.0, 0.0]",
                           "N = 2: K_0 = [5.756, 4.65]", "N = 5: K_0 = [12.948, 5.152]", "N = 10: K_0 = [18.028, 5.235]",
                           "N = 20: K_0 = [19.619, 5.261]", "N = 40: K_0 = [19.693, 5.262], value from 10 deg 0.2237, gap to K_inf 1.33e-04")),
    ("weekend.py", ("kp 2.00 N m/rad, the damping rule gives kd 0.400 N m s/rad",
                    "zeta 0.5: from 10 deg, past the horizon by 1.62 deg, within 2 % after 0.803 s",
                    "zeta 0.7: from 10 deg, past the horizon by 0.45 deg, within 2 % after 0.594 s",
                    "zeta 1.0: from 10 deg, past the horizon by 0.00 deg, within 2 % after 0.585 s",
                    "zeta 1.5: from 10 deg, past the horizon by 0.00 deg, within 2 % after 1.066 s",
                    "ki 0.0: tilt after 5 s +1.432 deg", "ki 5.0: tilt after 5 s +0.000 deg",
                    "983 iterations, K = [9.709, 1.159]", "natural frequency 22.36 rad/s, damping ratio 1.323",
                    "plain: past the horizon by 16.28 deg, within 2 % after 1.996 s",
                    "clamped: past the horizon by 3.88 deg, within 2 % after 1.408 s",
                    "kd = 0.90 x rule: past the horizon by 1.3e-02 deg, settles in 0.471 s, poles [-9.-4.36j -9.+4.36j]",
                    "kd = 0.95 x rule: past the horizon by 4.3e-04 deg, settles in 0.528 s, poles [-9.5-3.12j -9.5+3.12j]",
                    "kd = 1.00 x rule: past the horizon by 0.0e+00 deg, settles in 0.585 s, poles [-10.+0.j -10.+0.j]",
                    "kd = 1.05 x rule: past the horizon by 0.0e+00 deg, settles in 0.641 s, poles [-13.7+0.j -7.3+0.j]",
                    "kd = 1.10 x rule: past the horizon by 0.0e+00 deg, settles in 0.694 s, poles [-15.58+0.j -6.42+0.j]")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("plain, an overshoot of 100.7\\,\\% and 16.00\\,s to settle; clamped, 1.7\\,\\% and 4.07\\,s",
                 "with $k_{aw} = 1$, 2.1\\,\\% and 5.20\\,s; with $k_{aw} = 5$ and 20, no overshoot and 5.56 and 5.60\\,s",
                 "converges in 72 iterations and agrees with SciPy to a relative $2.2 \\times 10^{-10}$",
                 "takes 402 iterations and agrees to $1.1 \\times 10^{-9}$", "is 0.0774 and 13.1873",
                 "The pendulum's is 0.8537", "has 0.9735",
                 "$R = 0.01$ catches 48.2\\,\\% of the grid (from rest up to 29 degrees), $R = 0.1$ catches 53.7\\,\\% (33 degrees), $R = 1$ 49.3\\,\\% (30) and $R = 10$ 38.6\\,\\% (23)",
                 "the angle gain falling from 71.74 to 25.19",
                 "off the line by up to 33.2, 21.2, 18.2 and 14.2\\,mm, and ends 34.0, 19.6, 7.6 and 3.4\\,mm from $B$",
                 "the first gain is $(0, 0)$", "is 5.756, 12.948, 18.028 and 19.619, and at 40 steps $(19.693, 5.262)$, within $1.3 \\times 10^{-4}$",
                 "to the same 0.2237", "\\texttt{weekend.py} measures 1.62 and 0.45",
                 "it settles within 2\\,\\% after 0.803, 0.594, 0.585 and 1.066\\,s", "with $k_i = 5$ leaves 0.000 degrees",
                 "converges in 983 steps to $K = (9.709, 1.159)$", "a natural frequency of 22.36\\,rad/s and a damping ratio of 1.323",
                 "overshoots the horizon by 16.28 degrees and settles after 1.996\\,s; with clamping, by 3.88 degrees, after 1.408\\,s",
                 "the poles $-9 \\pm 4.36j$ and $-9.5 \\pm 3.12j$", "a double pole at $-10$", "$-13.7$, $-7.3$ and $-15.58$, $-6.42$",
                 "grows from 0.585 to 0.641 and 0.694\\,s", "$1.3 \\times 10^{-2}$ and $4.3 \\times 10^{-4}$ degrees",
                 "0.471 and 0.528\\,s", "1.432 degrees, which \\texttt{weekend.py} measures"):
        assert text in SOL, text


def test_hand_numbers():
    periods = [round(2 * math.pi / math.sqrt(k), 2) for k in (1, 4, 16)]
    assert periods == [6.28, 3.14, 1.57]
    assert (round(1 - math.cos(10), 3), round(1 - math.cos(20), 3), round(1 - math.cos(40), 3)) == (1.839, 0.592, 1.667)
    assert round(13 * math.pi, 1) == 40.8 and 9 < 3 * math.pi < 10 and 18 < 6 * math.pi < 20 and 36 < 12 * math.pi < 40
    g = 9.81 * math.sin(math.radians(5))
    assert round(g / 16, 4) == 0.0534 and round(g * 1000) == 855 and round(855 / 16) == 53
    assert round(math.sqrt(855)) == 29 and round(2 * math.sqrt(855), 1) == 58.5
    ab = (1.0375 * 0.0075 + 0.05 * 0.15, 0.75 * 0.0075 + 0.15)
    assert (round(ab[0], 5), round(ab[1], 5)) == (0.01528, 0.15562)
    assert math.isclose(0.0075 * ab[1] - ab[0] * 0.15, -0.001125) and math.isclose(0.15**2 * 0.05, 0.001125)
    assert 0.8537**144 < 2e-10 and round(0.9735**804 * 1e10) == 4
    assert round(1 - 14.2 / 33.2, 2) == 0.57 and round(1 - 3.4 / 34.0, 2) == 0.9 and 20 * 100 == 2000
    assert round(-1 / math.log(0.8537), 1) == 6.3
    over = [round(10 * math.exp(-math.pi * z / math.sqrt(1 - z * z)), 2) for z in (0.5, 0.7)]
    assert over == [1.63, 0.46]
    assert round(10 * math.exp(-math.pi * 0.9 / math.sqrt(1 - 0.81)), 3) == 0.015
    assert round(10 * math.exp(-math.pi * 0.95 / math.sqrt(1 - 0.9025)), 4) == 0.0007
    assert round(9.709 * math.radians(10), 2) == 1.69 and round(2 * math.radians(10), 2) == 0.35
    assert round(math.degrees(0.05 / 2), 3) == 1.432 and [round(0.4 * z, 2) for z in (0.5, 0.7, 1, 1.5)] == [0.2, 0.28, 0.4, 0.6]
    for text in ("6.28, 3.14 and 1.57\\,s", "ends at $1 - \\cos 10 = 1.839$", "$1 - \\cos 20 = 0.592$", "$1 - \\cos 40 = 1.667$",
                 "$13\\pi = 40.8$", "/ k_p = 0.855 / 16 = 0.0534$\\,m", "exceed 855\\,N/m", "$\\sqrt{855} = 29$\\,rad/s",
                 "$k_d = 2\\sqrt{855} = 58.5$", "= (0.01528, 0.15562)$", "= -0.001125$, which is $-0.15^2 \\times 0.05$",
                 "$0.8537^{144} \\approx 10^{-10}$", "$0.9735^{804} = 4 \\times 10^{-10}$", "by 57\\,\\% at most",
                 "90\\,\\% of the end error", "$-1 / \\ln 0.8537 = 6.3$ steps", "1.63 degrees for $\\zeta = 0.5$ and 0.46 for 0.7",
                 "the formula's 0.015 and 0.0007", "$9.709 \\times 0.1745 = 1.69$\\,N\\,m", "against 0.35 for the PD",
                 "$0.05 / 2 = 0.025$\\,rad, 1.432 degrees", "0.2, 0.28, 0.4 and 0.6\\,N\\,m\\,s/rad", "for $K_i < 2\\,000$"):
        assert text in SOL, text
