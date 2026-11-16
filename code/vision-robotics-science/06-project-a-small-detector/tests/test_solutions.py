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
    ("coco_sizes.py", ("small: 3308 boxes; area 5/50/95 %: 30 / 56 / 100 pixels; at 640 pixels, COCO small/medium/large 0% / 93% / 7%",
                       "large: 3245 boxes; area 5/50/95 %: 132 / 272 / 506 pixels; at 640 pixels, COCO small/medium/large 0% / 1% / 99%")),
    ("anchor_reach.py", ("grid 8, small: best anchor IoU median 0.39; reaching 0.5: 25%",
                         "grid 8, large: best anchor IoU median 0.59; reaching 0.5: 80%",
                         "grid 16, small: best anchor IoU median 0.59; reaching 0.5: 79%",
                         "grid 16, large: best anchor IoU median 0.69; reaching 0.5: 99%")),
]

SLOW = [
    ("interval_n.py", ("50 scenes: mAP 0.477 (0.381 to 0.570), width 0.189, width x sqrt(n) 1.34",
                       "100 scenes: mAP 0.499 (0.430 to 0.566), width 0.136", "200 scenes: mAP 0.478 (0.433 to 0.534), width 0.101",
                       "400 scenes: mAP 0.446 (0.417 to 0.488), width 0.071",
                       "800 scenes: mAP 0.463 (0.438 to 0.488), width 0.051, width x sqrt(n) 1.43")),
    ("paired_bug.py", ("IoU 0.5: bugged minus clean -0.005 (paired 95 % interval -0.008 to -0.002), 510 scenes",
                       "IoU 0.75: bugged minus clean -0.035 (paired 95 % interval -0.050 to -0.020), 510 scenes")),
    ("cells.py", ("first: worst three small/grey/texture/crowded 0.114; small/grey/texture/sparse 0.143; small/colour/texture/crowded 0.280",
                  "first: best large/colour/plain/sparse 0.985", "first: worst cell 0.114, predicted from its four slices 0.203",
                  "16 x 16: worst three small/grey/texture/sparse 0.221; small/grey/texture/crowded 0.224",
                  "16 x 16: best large/colour/texture/sparse 1.000", "16 x 16: worst cell 0.221, predicted from its four slices 0.490")),
    ("occlusion.py", ("first: recall by hidden share 0.00-0.00: 0.57 (5409); 0.00-0.25: 0.63 (791); 0.25-0.50: 0.41 (295); 0.50-1.00: 0.17 (58)",
                      "16 x 16: recall by hidden share 0.00-0.00: 0.75 (5409); 0.00-0.25: 0.79 (791); 0.25-0.50: 0.61 (295);"
                      " 0.50-1.00: 0.19 (58)")),
    ("weekend.py", ("12 small-object scenes (40 objects in the median): interval width median 0.321, from 0.212 to 0.480",
                    "drop 0.100 with q = 0.352 on 1008 scenes", "sd of the paired difference on all 1008 scenes 0.0073",
                    "= 21 scenes", "10 scenes: flagged in 8 of 20 draws", "20 scenes: flagged in 16 of 20 draws",
                    "41 scenes: flagged in 20 of 20 draws")),
    ("suite_power.py", ("golden set of 200 scenes: flagged 0 of 10; change on grey from -0.047 to +0.034",
                        "golden set of 500 scenes: flagged 0 of 10; change on grey from -0.035 to +0.004",
                        "golden set of 1000 scenes: flagged 2 of 10; change on grey from -0.029 to -0.001")),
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
    for text in ("30, 56 and 100 pixels", "132, 272 and 506", "93\\,\\% medium and 7\\,\\% large", "99\\,\\% large",
                 "0.189, 0.136, 0.101, 0.071 and 0.051", "between 1.34 and 1.43", "$-0.005$ at IoU 0.5, paired interval $-0.008$ to $-0.002$",
                 "$-0.035$ at 0.75, from $-0.050$ to $-0.020$", "median best anchor IoU of 0.39, and only 25\\,\\%",
                 "large ones 0.59 and 80\\,\\%", "small objects reach 0.59 and 79\\,\\%; large ones 0.69 and 99\\,\\%",
                 "crowded at 0.114 and sparse at 0.143", "predicts 0.203", "0.490 for the second's, measured 0.221",
                 "0.57 for the 5\\,409", "0.17 for the 58", "0.75, 0.79, 0.61 and 0.19", "width is 0.321",
                 "from 0.212 to 0.480", "below 0.352", "0.0073", "= 21$ scenes", "8 of 20 draws at 10 scenes, 16 of 20 at 20 and 20 of 20 at 41",
                 "from $-0.047$ to $+0.034$", "2 of 10, from $-0.029$ to $-0.001$"):
        assert text in SOL, text


def test_hand_numbers():
    assert round((1.4 / 0.04) ** 2, -2) == 1200
    assert round(1008 * (1.96 * 0.0073 / 0.10) ** 2) == 21
    assert round((24 - 3) / (24 + 3), 2) == 0.78 and round((12 - 3) / (12 + 3), 2) == 0.6
    assert round(0.780 - 0.818, 3) == -0.038
