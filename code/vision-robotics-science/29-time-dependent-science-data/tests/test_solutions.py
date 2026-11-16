"""The numbers the solutions quote, recomputed by their scripts (the slow ones train models,
so they are marked `reference`), and the hand computations."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("anytime.py", ("window at 1 per day: 0.02", "period 3.702 days: explains 86%",
                    "period 5.631 days: explains 17%", "period 0.358 days: explains 16%")),
    ("impute.py", ("true mean 20.33", "mean : mean 19.27, error on the missing hours 4.15",
                   "hour of day : mean 19.75, error on the missing hours 2.39",
                   "neighbours : mean 20.16, error on the missing hours 0.84")),
    ("buoy.py", ("68 reports; tide frequency 1.9324 per day",
                 "predicted aliases |f - k|: 0.9324, 0.0676, 1.0676",
                 "peak at 1.9323 per day (period 0.52 days): explains 91%",
                 "peak at 0.9323 per day (period 1.07 days): explains 91%",
                 "peak at 2.9324 per day (period 0.34 days): explains 89%",
                 "peak at 0.0678 per day (period 14.75 days): explains 87%")),
]
SLOW = [
    ("nights.py", ("20 nights: true period strongest in 71 of 100, a daily alias in 29",
                   "40 nights: true period strongest in 94 of 100, a daily alias in 6",
                   "80 nights: true period strongest in 100 of 100",
                   "160 nights: true period strongest in 100 of 100")),
    ("penalty.py", ("weight 0.0: data loss 0.00020, error from 5 to 30 0.241, energy at 30 0.055",
                    "weight 0.1: data loss 0.00015, error from 5 to 30 0.234, energy at 30 0.054",
                    "weight 1.0: data loss 0.00046, error from 5 to 30 0.169, energy at 30 0.030",
                    "weight 10.0: data loss 0.01140, error from 5 to 30 0.259, "
                    "energy at 30 0.006")),
    ("fewer.py", ("30 observations, noise 0.02: mass made, field -0.697, flux +0.000",
                  "10 observations, noise 0.02: mass made, field -0.741, flux +0.000",
                  "30 observations, noise 0.1: mass made, field -0.683, flux +0.000")),
]


def test_hand_computations():
    f = 1 / 3.7
    assert [round(x, 4) for x in (1 - f, 1 + f, 2 - f, 2 + f)] == [0.7297, 1.2703, 1.7297, 2.2703]
    assert [round(1 / x, 3) for x in (1 - f, 1 + f, 2 - f, 2 + f)] == [1.370, 0.787, 0.578, 0.440]
    assert round((20.33 - 0.74 * 19.27) / 0.26, 1) == 23.3
    tide = 24 / 12.42
    assert round(tide, 4) == 1.9324 and round(1 / abs(tide - 2), 1) == 14.8
    assert round(1 / 120, 3) == 0.008 and round(0.01140 / 0.02 ** 2) == 28
    for text in ("$m = (20.33 - 14.26)/0.26 \\approx 23.3$", "$24/12.42 = 1.9324$",
                 "$|1.9324 - 2| = 0.0676$ (14.8 days)", "about $1/120 = 0.008$ per day"):
        assert text in SOL, text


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
