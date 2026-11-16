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
    ("soft_exact.py", ("quadratic, weight 1e2: furthest left -1.0816 m, 81.6 mm past the wall",
                       "quadratic, weight 1e4: furthest left -1.0042 m, 4.2 mm past the wall",
                       "linear, weight 10: furthest left -1.0963 m, 96.3 mm past the wall",
                       "linear, weight 100: furthest left -1.0016 m, 1.6 mm past the wall",
                       "linear, weight 1000: furthest left -1.0000 m, 0.0 mm past the wall")),
    ("sensitivity.py", ("torque 0: |d x_100 / d u| = 15381.061", "torque 20: |d x_100 / d u| = 3935.335",
                        "torque 40: |d x_100 / d u| = 6416.084", "torque 60: |d x_100 / d u| = 160.428",
                        "torque 80: |d x_100 / d u| = 3.369", "torque 99: |d x_100 / d u| = 0.150",
                        "largest singular value of d x_100 / d x_0: 375927.6")),
    ("weekend.py", ("part 1: 0.19 m from the end at 1 m/s, two steps: forces [0.6, 0.2]",
                    "1.0 m/s: braking distance 0.500 m; shortest safe horizon 7; ceil(v / (2 a dt)) = 5, ceil(v / (a dt)) = 10",
                    "1.5 m/s: braking distance 1.125 m; shortest safe horizon 10; ceil(v / (2 a dt)) = 8, ceil(v / (a dt)) = 15",
                    "2.0 m/s: braking distance 2.000 m; shortest safe horizon 12; ceil(v / (2 a dt)) = 10, ceil(v / (a dt)) = 20",
                    "3.0 m/s: braking distance 4.500 m; shortest safe horizon 20; ceil(v / (2 a dt)) = 15, ceil(v / (a dt)) = 30",
                    "part 3: 2 m/s, horizon 8: hard fails at step 94; soft (1e4) stops 62.4 cm past the end",
                    "20 variables, 20 position constraints, 40 bounds; the hardest solve took 56 SLSQP iterations")),
]
SLOW = [
    ("ilqr_starts.py", ("seed 0: cost 420.7 after 300 iterations, converged False", "seed 3: cost 558.4 after 14 iterations",
                        "seed 4: cost 478.2 after 300 iterations, converged False", "seed 6: cost 443.9 after 13 iterations",
                        "seed 7: cost 421.4 after 300 iterations, converged False", "seed 2: cost 430.6 after 32 iterations",
                        "best 420.7, median 477.4, worst 560.3")),
    ("mpc_horizon.py", ("H = 20: cost 365.2; mean iterations 29.7; last second within 0.1 deg",
                        "H = 40: cost 906.3; mean iterations 41.3; last second within 178.7 deg",
                        "H = 60: cost 295.4; mean iterations 3.0; last second within 0.0 deg")),
    ("terminal_horizon.py", ("H = 4, terminal off: 95 starts solved, 15 fail later", "H = 4, terminal on : 38 starts solved, 0 fail later",
                             "H = 6, terminal off: 89 starts solved, 1 fail later", "H = 6, terminal on : 58 starts solved, 0 fail later",
                             "H = 8, terminal off: 88 starts solved, 0 fail later", "H = 8, terminal on : 75 starts solved, 0 fail later",
                             "H = 10, terminal off: 88 starts solved, 0 fail later", "H = 10, terminal on : 88 starts solved, 0 fail later")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_slow_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("lets the cart 81.6\\,mm past the wall at weight $10^2$ and 4.2\\,mm at $10^4$; the linear one 96.3\\,mm at weight 10, 1.6\\,mm at 100 and 0.0\\,mm at 1\\,000",
                 "ends at costs from 420.7 to 560.3, median 477.4; seeds 0, 4 and 7 stop at the cap of 300 iterations",
                 "converge in 13 to 32", "Four runs do better than the all-zero start's 469.6 and six do worse",
                 "with 20 steps the controller costs 365.2, needs 29.7 iterations per step on average and holds the pendulum within 0.1 degree",
                 "with 40 it costs 906.3 and fails, up to 178.7 degrees from the top; with 60 it costs 295.4",
                 "is 15\\,381.061 for the first torque, 3\\,935.335 at $k = 20$, 6\\,416.084 at 40, 160.428 at 60, 3.369 at 80 and 0.150 for the last",
                 "is 375\\,927.6", "give 95/15 and 38/0 (starts solved / failing later) at 4 steps, 89/1 and 58/0 at 6, 88/0 and 75/0 at 8, 88/0 and 88/0 at 10",
                 "$u = 2 (3, 1) / 10 = (0.6, 0.2)$", "0.500, 1.125, 2.000 and 4.500\\,m", "= 5, 8, 10 and 15 steps",
                 "= 11, 16, 21 and 31 steps always safe", "shortest safe horizons 7, 10, 12 and 20",
                 "fails at step 94", "stops 62.4\\,cm past the end", "20 variables (the braking forces), 20 position constraints",
                 "and 40 bounds", "took 56 SLSQP iterations"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(1 - 0.842, 3) == 0.158 and round(1.04**2 / 4, 3) == 0.270 and math.ceil(0.270 / 0.104) == 3
    assert 2 * (100 + 99 + 99 + 100) == 796 and 200 * 300 == 60000 and round(100 * 796 / 60000, 1) == 1.3
    # weekend part 1: p2 = 0.2 - 0.015 u0 - 0.005 u1 <= 0.19, minimum norm on 3 u0 + u1 = 2
    u0, u1 = 2 * 3 / 10, 2 * 1 / 10
    assert math.isclose(0.2 - 0.015 * u0 - 0.005 * u1, 0.19) and (u0, u1) == (0.6, 0.2)
    assert [v * v / 2 for v in (1, 1.5, 2, 3)] == [0.5, 1.125, 2.0, 4.5]
    assert [math.ceil(round(v / 0.2, 9)) for v in (1, 1.5, 2, 3)] == [5, 8, 10, 15]
    assert [math.ceil(round(v / 0.1, 9)) + 1 for v in (1, 1.5, 2, 3)] == [11, 16, 21, 31]
    assert 50 * 1000 / 1000 == 50 and 1000 / 50 == 20 and round(math.sqrt(15), 2) == 3.87
    for text in ("$1 - 0.842 = 0.158$\\,m", "$v^2 / (2a) = 1.04^2 / 4 = 0.270$\\,m", "$\\lceil 0.270 / 0.104 \\rceil = 3$ steps",
                 "$2 \\times (100 + 99 + 99 + 100) = 796$ non-zeros, 1.3\\,\\%", "60\\,000 entries",
                 "$3 u_0 + u_1 \\ge 2$", "about every 20\\,s"):
        assert text in SOL, text
