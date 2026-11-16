"""The numbers the solutions quote, recomputed by their scripts (slow ones evaluate or train
cached policies and locators, which a fresh checkout must train first), and the hand
computations."""
import math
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


def run(script, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("noisy_log.py", ("10 s, noise (0.0, 0.0): R^2 0.999; mass 1.174, viscous 0.254, coulomb 0.173, delay 0.019",
                      "10 s, noise (0.002, 0.02): R^2 0.991; mass 1.151, viscous 0.246, coulomb 0.181, delay 0.018",
                      "10 s, noise (0.01, 0.1): R^2 0.831; mass 1.091, viscous 0.221, coulomb 0.206, delay 0.014",
                      "40 s, noise (0.0, 0.0): R^2 0.995; mass 1.194, viscous 0.269, coulomb 0.152, delay 0.019",
                      "40 s, noise (0.002, 0.02): R^2 0.969; mass 1.177, viscous 0.267, coulomb 0.146, delay 0.018",
                      "40 s, noise (0.01, 0.1): R^2 0.602; mass 1.139, viscous 0.258, coulomb 0.132, delay 0.016")),
    ("best_of_five.py", ("p 0.5, best of 1: reported 0.500", "p 0.5, best of 5: reported 0.558", "p 0.5, best of 20: reported 0.593",
                         "p 0.9, best of 1: reported 0.900", "p 0.9, best of 5: reported 0.934", "p 0.9, best of 20: reported 0.952")),
]
SLOW = [
    ("factor_pairs.py", ("mass and viscous: 5%", "mass and coulomb: 50%", "mass and delay: 45%", "mass and noise: 45%",
                         "viscous and coulomb: 11%", "viscous and delay: 98%", "viscous and noise: 96%", "coulomb and delay: 50%",
                         "coulomb and noise: 70%", "delay and noise: 100%")),
    ("styles.py", ("1 styles: error on real 9.8 cm", "10 styles: error on real 21.8 cm", "100 styles: error on real 1.7 cm")),
    ("longer.py", ("seed 1, 24,000 decisions: sim 59%, robot 45%", "seed 1, 48,000 decisions: sim 100%, robot 80%",
                   "seed 3, 24,000 decisions: sim 100%, robot 12%", "seed 3, 48,000 decisions: sim 100%, robot 80%")),
    ("weekend.py", ("width 0.00: sim 1.00, robot 0.11", "width 0.25: sim 1.00, robot 0.37", "width 0.50: sim 1.00, robot 0.88",
                    "width 0.75: sim 0.92, robot 0.92", "width 1.00: sim 0.87, robot 0.61", "width 1.50: sim 0.92, robot 0.50",
                    "width 2.50: sim 0.64, robot 0.16")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_fast_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_the_weekend_fit():
    out = run("weekend.py", "--fit-only")
    assert "(-6, +4.46), (-4, +3.19), (-2, +2.17), (+2, -2.21), (+4, -3.10), (+6, -4.41)" in out
    assert "fit: friction 1.012, damping 0.561 (as accelerations); for a rod of 1.15 kg 0.388 N m and 0.215 N m s/rad" in out


def test_quoted_in_the_solutions():
    for text in ("mass and damping 5\\,\\%, mass and friction 50\\,\\%, mass and delay 45\\,\\%, mass and noise 45\\,\\%, damping and friction 11\\,\\%, damping and delay 98\\,\\%, damping and noise 96\\,\\%, friction and delay 50\\,\\%, friction and noise 70\\,\\%, delay and noise 100\\,\\%",
                 "9.8\\,cm with 1 style, 21.8\\,cm with 10 and 1.7\\,cm with 100", "$R^2$ 0.999, 0.991 and 0.831",
                 "masses 1.174, 1.151 and 1.091, dampings 0.254, 0.246 and 0.221, frictions 0.173, 0.181 and 0.206 and delays 0.019, 0.018 and 0.014\\,s",
                 "$R^2$ 0.995, 0.969 and 0.602, with masses 1.194, 1.177 and 1.139, dampings 0.269, 0.267 and 0.258, frictions 0.152, 0.146 and 0.132 and delays 0.019, 0.018 and 0.016",
                 "for $p = 0.5$: 0.500, 0.558 and 0.593 for $k = 1$, 5 and 20; for $p = 0.9$: 0.900, 0.934 and 0.952",
                 "seed 1, 59\\,\\% in \\texttt{sim} and 45\\,\\% on the robot at 24\\,000 decisions, 100 and 80\\,\\% at 48\\,000; seed 3, 100 and 12\\,\\% at 24\\,000, 100 and 80\\,\\% at 48\\,000",
                 "$d = (19.54 \\times 112 - 24 \\times 87.14) / 96 = 1.012$ and $c = (6 \\times 87.14 - 24 \\times 19.54) / 96 = 0.561$",
                 "$1.012 \\times 1.15 / 3 = 0.388$\\,N\\,m", "$0.561 \\times 1.15 / 3 = 0.215$",
                 "1.00 and 0.11 at width 0, 1.00 and 0.37 at 0.25, 1.00 and 0.88 at 0.5, 0.92 and 0.92 at 0.75, 0.87 and 0.61 at 1, 0.92 and 0.50 at 1.5, 0.64 and 0.16 at 2.5"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(3 / 2.555, 3) == 1.174 and round(0.992 / 2.555, 3) == 0.388 and round(0.388 * 50, 1) == 19.4
    assert round(3 / 1.563, 2) == 1.92 and round(math.sqrt(60), 2) == 7.75
    assert round(2 / 0.26, 2) == 7.69 and round((2 - 0.2) / 0.26, 2) == 6.92
    assert round(0.1 * math.sqrt(2) / 0.05, 1) == 2.8
    z = np.random.default_rng(0).standard_normal((400_000, 20))
    assert round(float(z[:, :5].max(1).mean()), 2) == 1.16 and round(float(z.max(1).mean()), 2) == 1.87
    assert round(float(z[:, :10].max(1).mean()), 2) == 1.54
    assert round(0.5 + 0.05 * 1.163, 3) == 0.558 and round(0.5 + 0.05 * 1.867, 3) == 0.593
    assert round(0.9 + 0.03 * 1.163, 3) == 0.935 and round(0.9 + 0.03 * 1.867, 3) == 0.956
    assert round(1.54 * math.sqrt(0.8 * 0.2 / 50), 2) == 0.09
    w = np.array([-6, -4, -2, 2, 4, 6.0])
    a = np.array([4.46, 3.19, 2.17, -2.21, -3.10, -4.41])
    x1, x2 = -np.sign(w), -w
    assert (x1 @ x1, x1 @ x2, x2 @ x2) == (6, 24, 112) and round(float(x1 @ a), 2) == 19.54 and round(float(x2 @ a), 2) == 87.14
    assert round((19.54 * 112 - 24 * 87.14) / 96, 3) == 1.012 and round((6 * 87.14 - 24 * 19.54) / 96, 3) == 0.561
    for text in ("three fifths, 0.6, of a decision's torque acts within it and two fifths, 0.4", "$3 / 2.555 = 1.174$\\,kg",
                 "$0.992 / 2.555 = 0.388$", "$0.388 \\times 50 = 19.4$\\,ms", "$3 / 1.563 = 1.92$\\,kg", "$\\omega = \\sqrt{60} = 7.75$\\,rad/s",
                 "$\\omega = 2 / 0.26 = 7.69$\\,rad/s", "$(2 - 0.2) / 0.26 = 6.92$\\,rad/s", "$0.1\\sqrt{2} / 0.05 = 2.8$\\,rad/s$^2$",
                 "1.163 for $k = 5$ and 1.867 for $k = 20$", "$0.9 + 0.03 \\times 1.163 = 0.935$", "$0.9 + 0.03 \\times 1.867 = 0.956$",
                 "about $1.54\\sqrt{p(1-p)/n}$", "about 9 points", "The determinant is $6 \\times 112 - 24^2 = 96$"):
        assert text in SOL, text
