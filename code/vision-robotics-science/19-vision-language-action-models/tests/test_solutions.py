"""The numbers the solutions quote, recomputed by their scripts (slow ones roll out cached
models, which a fresh checkout must train first), and the hand computations."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, cwd=EXERCISES,
                         check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("phases.py", ("success 150 of 240", "named block pushed too little 64 of 240", "no block moved 26 of 240")),
    ("swap.py", ("80 scenes; the block that moved most: {'none': 13, 'second colour': 50, 'first colour': 17}",)),
    ("state_inputs.py", ("hiding nothing : 62% succeed", "hiding the hand's place : 0% succeed",
                         "hiding the distance pushed : 58% succeed")),
    ("fewest_bins.py", ("2 bins: worst error 15.00 cm/s, replayed 10%", "3 bins: worst error 10.00 cm/s, replayed 8%",
                        "4 bins: worst error 7.50 cm/s, replayed 9%", "6 bins: worst error 5.00 cm/s, replayed 29%",
                        "8 bins: worst error 3.75 cm/s, replayed 29%", "12 bins: worst error 2.50 cm/s, replayed 56%",
                        "16 bins: worst error 1.88 cm/s, replayed 74%", "24 bins: worst error 1.25 cm/s, replayed 95%",
                        "32 bins: worst error 0.94 cm/s, replayed 99%")),
]


def test_intervals():
    out = run("intervals.py")
    for text in ("seen : 62% of 240, 95% interval 56% to 68%", "held out: 64% of 80, 95% interval 53% to 73%",
                 "difference +1%, z = 0.20"):
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_quoted_in_the_solutions():
    for text in ("150 successes of 240, 64 scenes in which the named block was pushed too little, and 26 in which no block moved",
                 "in 64 of the 90 failures",
                 "seen, 150 of 240, 62\\,\\%, from 56\\,\\% to 68\\,\\%; held out, 51 of 80, 64\\,\\%, from 53\\,\\% to 73\\,\\%; a difference of $+1$ point, $z = 0.20$",
                 "the second colour's block moved most in 50, the first colour's in 17, and none in 13",
                 "10\\,\\% with 2 bins, 8\\,\\% with 3, 9\\,\\% with 4, 29\\,\\% with 6 and with 8, 56\\,\\% with 12, 74\\,\\% with 16, 95\\,\\% with 24 and 99\\,\\% with 32",
                 "62\\,\\% with the full state, 0\\,\\% with the hand's place hidden, and 58\\,\\% with the distance pushed hidden"):
        assert text in SOL, text


def test_hand_numbers():
    assert [round(0.3 / b * 100, 2) for b in (8, 64, 256)] == [3.75, 0.47, 0.12]
    assert 16 + 5 + 1 + 3 == 25 and 25 * 10 == 250 and 3 * 10 == 30
    assert 150 + 64 + 26 == 240 and 240 - 150 == 90 and 80 - 51 == 29 and 10 + 13 + 6 == 29
    assert round(2 * 1.96**2 * 0.24 / 0.05**2) == 738
    assert (224 // 16) ** 2 == 196 and 196 + 12 + 1 + 5 == 214 and 214 * 5 == 1070 and round(196 / 214 * 100) == 92
    assert 0.2 * 0.5 / 20 == pytest.approx(0.005) and math.ceil(0.2 * 1 / math.radians(1)) == 12
    assert round(0.2 * 1 / math.radians(1), 1) == 11.5
    pbar = 0.675
    n = (1.96 * math.sqrt(2 * pbar * (1 - pbar)) + 0.84 * math.sqrt(0.6 * 0.4 + 0.75 * 0.25)) ** 2 / 0.15**2
    assert round(n) == 152 and round(152 / 6) == 25
    assert 7e9 * 2 / 1e9 == 14
    assert round(100_000 / 8) == 12_500 and round(100_000 / 256) == 391
    for text in ("3.75\\,cm/s for 8 bins, 0.47\\,cm/s for 64 and 0.12\\,cm/s for 256", "250 tokens read and 30 written",
                 "$196 + 12 + 1 + 5 = 214$ tokens", "1\\,070 tokens a second", "$B \\ge 20$", "$B \\ge 11.5$: 12 bins",
                 "\\approx 152", "about 25 for each of the six", "is 14\\,GB per step",
                 "about $2 \\times 1.96^2 \\times 0.24 / 0.05^2 \\approx 740$"):
        assert text in SOL, text
