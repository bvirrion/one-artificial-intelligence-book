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
    out = subprocess.run([sys.executable, *script.split()], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("dice_hand.py", ("intersection 12, union 20, IoU 0.6000, Dice 0.7500", "largest gap between Dice and 2 IoU / (1 + IoU): 1.1e-16",
                      "IoU 0.25: Dice 0.400", "IoU 0.9: Dice 0.947")),
    ("receptive.py", ("stride 1: receptive field 31, jump 8", "depends on input columns 17 to 47: 31 pixels")),
    ("bilinear.py", ("[[ 0. 1. 3. 4.] [ 2. 3. 5. 6.] [ 6. 7. 9. 10.] [ 8. 9. 11. 12.]]",)),
    ("overlap.py", ("kernel 3, stride 2: taps per inner pixel [1, 2]", "kernel 4, stride 2: taps per inner pixel [2]",
                    "kernel 5, stride 2: taps per inner pixel [2, 3]", "kernel 12, stride 8: taps per inner pixel [1, 2]",
                    "kernel 16, stride 8: taps per inner pixel [2]")),
    ("absent_class.py", (" 1 pixels of an absent class: mean over classes seen in either map 0.667, over classes in the truth 1.000",
                         " 5 pixels of an absent class: mean over classes seen in either map 0.666, over classes in the truth 0.999",
                         "50 pixels of an absent class: mean over classes seen in either map 0.662, over classes in the truth 0.993")),
    ("average_mask.py", ("q = 0.5: one output learns p = 0.5000; expected loss 0.6931", "q = 0.3: one output learns p = 0.3000; expected loss 0.6109",
                         "p = 0.0020 and 0.9980")),
    ("dice_gradient.py", ("share of pixels: [0.895, 0.035, 0.025, 0.017, 0.029]",
                          "cross-entropy: share of the gradient by true class [0.895, 0.035, 0.025, 0.017, 0.029]",
                          "Dice: share of the gradient by true class [0.627, 0.119, 0.09, 0.063, 0.101]")),
    ("weekend.py", ("Dice of a 4 x 4 square and the same square one row lower: 0.7500",
                    "2 cells placed, 2.00 visible: components count 1.82 (lost 8.8%); split count 1.96 (error -2.2%)",
                    "4 cells placed, 4.00 visible: components count 3.04 (lost 24.1%); split count 3.88 (error -3.1%)",
                    "6 cells placed, 6.00 visible: components count 3.92 (lost 34.8%); split count 5.62 (error -6.4%)",
                    "8 cells placed, 7.99 visible: components count 4.08 (lost 49.0%); split count 7.08 (error -11.4%)")),
]
# These read the cached mask head and detector, or train them (minutes) on a fresh checkout.
SLOW = [
    ("roi_quantise.py", ("exact boxes: mean mask IoU 0.942, below 0.5: 0.1%", "snapped to 2 pixels: mean mask IoU 0.933, below 0.5: 0.4%",
                         "snapped to 4 pixels: mean mask IoU 0.909, below 0.5: 2.2%", "snapped to 8 pixels: mean mask IoU 0.858, below 0.5: 6.6%")),
    ("weekend.py --models", ("2 cells: instance model counts 1.92 (error -4.0%)", "4 cells: instance model counts 3.62 (error -9.6%)",
                             "6 cells: instance model counts 5.16 (error -14.1%)", "8 cells: instance model counts 6.28 (error -21.4%)")),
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
    for text in ("IoU $12/20 = 0.6$", "0.400, 0.667, 0.857 and 0.947", "$1.1 \\times 10^{-16}$", "17 to 47, 31 pixels",
                 "$(0, 1, 3, 4)$", "0.667", "0.666 and 0.662 against 0.999 and 0.993", "$0.6931 = \\ln 2$", "0.6109",
                 "$p = 0.0020$ and $0.9980$", "0.627", "0.119, 0.090, 0.063 and 0.101", "8.8\\,\\%", "24.1\\,\\%", "34.8\\,\\%",
                 "49.0\\,\\%", "$-2.2\\,\\%$", "$-3.1\\,\\%$", "$-6.4\\,\\%$", "$-11.4\\,\\%$", "7.08 cells counted for 7.99, against 4.08",
                 "mean IoU of 0.942, and 0.1\\,\\% of them", "0.933 and 0.4\\,\\%", "0.909 and 2.2\\,\\%", "0.858 and 6.6\\,\\%",
                 "1.92, 3.62, 5.16 and 6.28", "$-4.0$, $-9.6$, $-14.1$ and $-21.4\\,\\%$", "4.0, 9.6, 14.1 and 21.4\\,\\%",
                 "2.2, 3.1, 6.4 and 11.4\\,\\%", "0.487 against the object and 0.725", "0.541 and 0.852"):
        assert text in SOL, text


def test_hand_numbers():
    assert 2 * 12 / 32 == 0.75 and round(2 * 0.6 / 1.6, 4) == 0.75
    assert [round(2 * i / (1 + i), 3) for i in (0.25, 0.5, 0.75, 0.9)] == [0.4, 0.667, 0.857, 0.947]
    r, j = 1, 1
    for k, s in [(3, 2), (3, 2), (3, 2), (3, 1)]:
        r, j = r + (k - 1) * j, j * s
    assert r == 31
