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
    ("assignment.py", ("Hungarian: track -> detection [1, 0, 2], total IoU 1.45", "greedy: pairs [(0, 0), (2, 2)], total IoU 1.00")),
    ("mota_hand.py", ("10 % missed: MOTA = 1 - (18 + 0 + 0) / 180 = 0.900", "every frame swapped: MOTA = 1 - (0 + 0 + 59) / 180 = 0.672",
                      "one swap per crossing: MOTA = 1 - (0 + 0 + 2) / 180 = 0.989")),
    ("crossing.py", ("1 pixels per frame: IoU 0.778", "2 pixels per frame: IoU 0.600", "4 pixels per frame: IoU 0.333",
                     "6 pixels per frame: IoU 0.143", "8 pixels per frame: IoU 0.000")),
    ("rectangular.py", ("3 x 2: pairs kept [(0, 0), (2, 1)], IoUs [0.7, 0.65]", "padded with 0: pairs kept [(0, 0), (2, 1)]",
                        "padded with 1: pairs kept [(0, 0), (2, 1)]")),
    ("velocity_noise.py", ("k = 2: measured 0.502", "= 0.500", "k = 3: measured 0.250", "k = 5: measured 0.112", "k = 10: measured 0.039")),
    ("receptive3d.py", ("last feature map: (2, 4, 4)", "output time 0: input frames [0, 1, 2, 3, 4]",
                        "output time 1: input frames [0, 1, 2, 3, 4, 5, 6, 7]", "receptive field 9 frames")),
    ("weekend.py", ("Hungarian pairs [0, 1, 2], total IoU 1.8", "standard deviation per coordinate [0.501, 0.501]",
                    "frame 19: bird A by track 1, bird B by -", "frame 20: bird A by track 0, bird B by 1",
                    "{'misses': 1, 'switches': 2, 'MOTA': 0.875}",
                    "0.5 pixels per frame: IoU tracker 69%, constant velocity 42%", "1 pixels per frame: IoU tracker 80%, constant velocity 19%",
                    "2 pixels per frame: IoU tracker 91%, constant velocity 2%", "3 pixels per frame: IoU tracker 90%, constant velocity 0%",
                    "4 pixels per frame: IoU tracker 88%, constant velocity 0%", "6 pixels per frame: IoU tracker 72%, constant velocity 0%")),
]
# Exact digits over many generated clips, 10 to 20 s each.
SLOW = [
    ("majority.py", ("nearest: share of frames on the ball's main track 0.973, lowest ball 0.583",
                     "IoU + Hungarian: share of frames on the ball's main track 0.993, lowest ball 0.833",
                     "+ velocity, coasting: share of frames on the ball's main track 0.988, lowest ball 0.650",
                     "nearest: share of frames on the ball's main track 0.519, lowest ball 0.317",
                     "IoU + Hungarian: share of frames on the ball's main track 0.869, lowest ball 0.450",
                     "+ velocity, coasting: share of frames on the ball's main track 0.881, lowest ball 0.483")),
    ("motion_rule.py", ("agrees in 90%: accuracy 1.000", "agrees in 50%: accuracy 1.000", "agrees in 10%: accuracy 1.000")),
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
    for text in ("$0.55 + 0.50 + 0.40 = 1.45$", "Total 1.00", "$1 - 59/180 = 0.672$", "$1 - 2/180 = 0.989$", "0.778 at 1 pixel per frame",
                 "0.143 at 6", "0.502 and 0.500", "0.039 and 0.039", "frames 0 to 4", "accuracy 1.000",
                 "0.973 for nearest, 0.993 for IoU with Hungarian and 0.988", "0.583, 0.833 and 0.650", "0.519, 0.869 and 0.881",
                 "0.317, 0.450 and 0.483", "0.501 for both", "$= 1 - (1 + 0 + 2)/24 = 0.875$", "69 and 42\\,\\% at 0.5", "80 and 19\\,\\% at 1",
                 "91 and 2\\,\\% at 2", "72 and 0\\,\\% at 6", "99.3\\,\\%"):
        assert text in SOL, text


def test_hand_numbers():
    from scipy.stats import norm
    assert round(norm.cdf(-1), 2) == 0.16 and f"{norm.cdf(-4):.0e}" == "3e-05"
    assert round((8 - 3) / (8 + 3), 3) == 0.455 and round(365 / 3600, 3) == 0.101 and round(6 / 3600, 3) == 0.002
    r, j = 1, 1
    for k, s in [(3, 1), (3, 2), (3, 2)]:
        r, j = r + (k - 1) * j, j * s
    assert (r, j) == (9, 4)
