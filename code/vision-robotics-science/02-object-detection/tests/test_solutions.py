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
    ("by_hand.py", ("intersection 16, union 96, IoU 0.1667", "3 pixels apart side by side: IoU 0.5385",
                    "4 pixels apart side by side: IoU 0.4286", "= 0.5 at d = 3.333")),
    ("ap_hand.py", ("rank 3: FP recall 0.40 precision 0.667", "rank 7: TP recall 0.80 precision 0.571",
                    "AP all points 0.6643; eleven points 0.6948")),
    ("anchors_count.py", ("8 x 8 cells x 3 = 192 anchors", "37 x 62 cells x 9 = 20646 anchors")),
    ("offsets.py", ("largest round-trip error 1.4e-14 pixels", "width 4: offset tw + 0.1 gives width 4.421, times 1.1052",
                    "width 16: offset tw + 0.1 gives width 17.683", "width 64: offset tw + 0.1 gives width 70.731",
                    "width -0.2; through exp: 0.301")),
    ("greedy_match.py", ("[[0.538 0.538] [1. 0.25 ]]", "greedy by score: true positives [True, False]",
                         "true positives 2")),
    ("weekend.py", ("intersection 160, union 352, IoU 0.4545", "intersection 100, union 412, IoU 0.2427",
                    "[0.882 1. 0.524 0.185 0. ]", "NMS at 0.5: keeps boxes at x = [1, 12, 30]",
                    "NMS at 0.7: keeps boxes at x = [1, 12, 30, 6]",
                    "recall [0.25, 0.5, 0.5, 0.75, 0.75] precision [1.0, 1.0, 0.667, 0.75, 0.6] AP 0.6875",
                    "NMS at 0.5 keeps [0, 1, 2, 3]; AP after it 0.6875", "random order: 2.889 kept",
                    "= 8.62; every box counted from d = 11", "= 5.33; every box counted from d = 7",
                    "= 2.82; every box counted from d = 4",
                    "2.02 2.85 2.96 4.17 5.89 6.00")),
]
# These read the trained detector from the cache, or train it (minutes) on a fresh checkout.
SLOW = [
    ("per_class_nms.py", ("NMS at 0.3: all classes together mAP 0.705, 2.44 boxes per image; class by class 0.721, 3.65",
                          "NMS at 0.5: all classes together mAP 0.709, 3.07 boxes per image; class by class 0.720, 4.06")),
    ("easy_negatives.py", ("91615 easy negatives (p < 0.1), 802 other negatives, 1982 positives",
                           "cross-entropy: easy negatives carry 6.5% of the loss, positives 66.5%",
                           "focal: easy negatives carry 0.1% of the loss, positives 57.0%",
                           "easy negatives would carry 97.3%", "easy negatives would carry 24.3%")),
    ("roi_rounding.py", ("two stages 0.875",)),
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
    for text in ("$16/96 = 0.1667$", "$d = 10/3 = 3.333$", "0.6643", "0.6948", "0.6000000000000001", "20\\,646", "$1.4 \\times 10^{-14}$",
                 "4.421", "70.731", "$e^{-1.2} = 0.301$", "0.705", "0.721", "3.65", "91\\,615", "6.5\\,\\%",
                 "97.3\\,\\%", "24.3\\,\\%", "0.875", "0.4545", "0.2427", "0.6875", "2.889", "8.62, 5.33 and 2.82"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(0.2 * (1 + 1 + 0.75 + 4 / 7), 4) == 0.6643
    assert round((5 + 1.5 + 2 * 4 / 7) / 11, 4) == 0.6948
    assert 0.6 < __import__('numpy').linspace(0, 1, 11)[6]
    assert round((1 - 2.718281828 ** -2) / 2, 3) == 0.432
    assert round(0.065 * 521 / (0.065 * 521 + 0.935), 3) == 0.973
