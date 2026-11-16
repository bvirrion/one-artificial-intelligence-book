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
    ("stripes.py", ("ring: a 15 cm stripe covers 0.32 px", "above: a 15 cm stripe covers 3.74 px")),
]

# These read the chapter's cached runs; on a cold cache they train them first (minutes to an hour).
SLOW = [
    ("final_surfaces.py", ("floor 1928 px first 19.2 dB passing 27.4 dB share of the passing error 55%",
                           "table top 703 px first 15.2 dB passing 26.2 dB share of the passing error 26%",
                           "block 162 px first 18.0 dB passing 25.2 dB share of the passing error 8%")),
    ("grid_threshold.py", ("threshold 0.1: 27.0% of cells, 36.0% of samples evaluated, 28.0 dB",
                           "threshold 32.0: 14.6% of cells, 18.2% of samples evaluated, 27.9 dB",
                           "threshold 128.0: 6.0% of cells, 6.5% of samples evaluated, 14.8 dB",
                           "threshold 512.0: 0.0% of cells, 0.0% of samples evaluated, 7.4 dB")),
    ("barf.py", ("believed poses: last batch 17.6 dB, above 20.2 dB",
                 "refined, coarse to fine: last batch 25.4 dB, above 12.1 dB",
                 "rotation error left: median 0.32 deg, largest 0.65 deg",
                 "learnt frame: scale 1.041, turned 0.05 deg, shifted 17 cm; centres left 1.3 cm apart",
                 "held-out above: 12.1 dB at the true poses, 26.3 dB moved into the learnt frame",
                 "held-out ring: 10.5 dB at the true poses, 21.3 dB moved into the learnt frame")),
    ("split_rings.py", ("40 low: ring 26.6 dB, above 19.7 dB, 4.3 min",
                        "20 low + 20 high: ring 25.9 dB, above 28.1 dB, 3.8 min")),
    ("few_cameras.py", ("40 cameras: training views 26.6 dB, held-out ring 26.6 dB, gap 0.0 dB from above 19.7 dB",
                        "10 cameras: training views 27.2 dB, held-out ring 25.7 dB, gap 1.4 dB from above 19.0 dB")),
    ("weekend.py", ("3.6 deg above the top: from above, table top 15.7 dB", "held-out ring 26.6 dB",
                    "12.0 deg above the top: from above, table top 21.0 dB", "held-out ring 24.0 dB",
                    "22.5 deg above the top: from above, table top 25.2 dB", "held-out ring 21.8 dB",
                    "34.2 deg above the top: from above, table top 26.4 dB", "held-out ring 18.8 dB")),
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
    for text in ("\\texttt{stripes.py} measures 0.32", "measured 3.74", "The floor now holds 55\\,\\% of the remaining squared error and the table top 26\\,\\%",
                 "the occupied cells fall from 27.0\\,\\% to 14.6\\,\\%, the evaluated samples from 36.0\\,\\% to 18.2\\,\\%",
                 "At 128, only 6.0\\,\\% of the cells remain and the view falls to 14.8\\,dB", "it is the sky alone, 7.4\\,dB",
                 "the last batch reaches 25.4\\,dB against 17.6", "a median of 0.32 (largest 0.65)",
                 "it scores 12.1\\,dB from above and 10.5 on the ring", "a scale of 1.041 and a shift of 17\\,cm",
                 "agree to 1.3\\,cm", "gives 26.3\\,dB from above and 21.3 on the ring, against 20.2 and 18.7",
                 "26.6\\,dB on the held-out ring, 19.7 from above", "25.9 on the ring and 28.1 from above",
                 "passes the acceptance test in 3.8 minutes", "a gap of 1.4\\,dB", "from 19.0 to 19.7\\,dB",
                 "a table top from above of 15.7, 21.0, 25.2 and 26.4\\,dB", "from 26.6 to 24.0, 21.8 and 18.8\\,dB",
                 "it gains 8.4\\,dB, from 19.7 to 28.1"):
        assert text in SOL, text


def test_hand_numbers():
    assert round(10 ** (-27 / 20), 4) == 0.0447 and round(255 * 10 ** (-27 / 20), 1) == 11.4
    per_point = (3 + 6 * 6) + 2 * 4 * 128 + 2 * 64 + 3 + 8
    assert per_point == 1202 and per_point * 4 == 4808 and round(512 * 48 * 4808 / 1e6) == 118
    assert int(1.5e9 / (48 * 4808)) == 6499
    paper = 63 + 24 + 2 * 8 * 256 + 256 + 2 * 128 + 1 + 3 + 8
    assert paper == 4707 and round(paper * 4 / 1e3, 1) == 18.8 and round(paper * 4 * 4096 * 256 / 1e9, 1) == 19.7
    assert round(100 * 0.15 * math.sin(math.radians(3.6)) / 3.0, 2) == 0.31
    assert round(100 * 0.15 * math.sin(math.radians(42.6)) / 2.72, 1) == 3.7
    assert round(1 - math.exp(-0.5 * 3.4 / 48), 3) == 0.035
    for text in ("an RMS error of $10^{-27/20} = 0.0447$ of the range, 11.4 levels out of 255", "1\\,202 floats, 4\\,808 bytes",
                 "$1.5 \\times 10^9 / (48 \\times 4\\,808) = 6\\,499$ rays", "4\\,707 floats, 18.8\\,kB per point", "about 19.7\\,GB",
                 "$100 \\times 0.15 \\times \\sin 3.6^\\circ / 3.0 = 0.31$ pixels", "is an opacity of about 0.035"):
        assert text in SOL, text
