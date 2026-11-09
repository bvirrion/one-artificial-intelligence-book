"""The numbers the solutions quote, recomputed by their scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout


@pytest.mark.parametrize(("script", "expected"), [
    ("fd_two_arms.py", ("exact [-0.104994  0.104994], finite differences [-0.104994  0.104994]", "1.119203 1.119203")),
    ("slope.py", ("slope 0.1048", "slope 0.2500", "slope 0.1330", "slope 0.0119")),
    ("broadcast.py", ("shape (3, 3); right 5.0752; wrong 13.8155", "[-6.0, -6.0, -6.0]", "[-3.0, -2.0, -1.0]")),
    ("past_rewards.py", ("E[r1 * score of a2] = [0. 0.]", "[-1.47  1.47]")),
    ("batch_equiv.py", ("median   36.4 episodes, range  24.2 to   53.3", "median   66.7 episodes, range  47.1 to   80.0",
                        "median   88.9 episodes, range  80.0 to  133.3")),
    ("entropy_grad.py", ("H 1.0314", "[ 0.103371  0.098481  0.129658 -0.33151 ]", "uniform policy: [0. 0. 0. 0.]")),
    ("action_fix.py", ("correction [-0.105  0.105]", "corrected mean [-0.1054  0.1054], variance 0.00198",
                       "biased    mean [-0.0005  0.0005], variance 0.00198")),
    ("wrong_weighting.py", ("d = [1.2718 0.6673 0.6447], largest error 0.0000", "d = [1.367  0.8121 0.7805], largest error 0.1144")),
    ("weekend.py", ("equal to E[g]: 43.2", "p = 0.1192; E[g] = 0.1050", "variance 0.4764", "b = 1.1192: variance 0.1659",
                    "b = 1.8808: variance 0.1050, ratio to the mean's 0.6329", "best: 0.0609", "= 0.1050",
                    "= 0.00332", "variance 0.4784", "variance 0.1664", "variance 0.1048", "p = 0.9: gap 0.0576, floor 0.0900")),
])
def test_solution_numbers(script, expected):
    out = run(script)
    for x in expected:
        assert x in out
