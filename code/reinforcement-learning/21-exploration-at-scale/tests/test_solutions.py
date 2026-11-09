"""The numbers the solutions quote, recomputed by their scripts. Speeds are measured, so the weekend test checks them
only within wide bounds."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (HERE.parents[2] / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text()).split())


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("geometric.py", ("N 4: mean 1/p = 16, median 11, standard deviation 15; 2,000 seeds: mean 16.0, median 11",
                      "N 10: mean 1/p = 1024, median 710, standard deviation 1023; 2,000 seeds: mean 987.1, median 681",
                      "needs more than 3,000 episodes: 0.053")),
    ("bonus_cost.py", ("beta / sqrt(n) < cost from n = 40,000 visits", "2 beta sqrt(n) = 40.0, exactly 39.9",
                       "with beta 0.01: from n = 400")),
    ("buckets.py", ("4 bits: 16 buckets for 121 cells, the largest holds 15; the start shares with 9, the goal with 10",
                    "8 bits: 78 buckets for 121 cells, the largest holds 5; the start shares with 0, the goal with 0",
                    "16 bits: 120 buckets for 121 cells, the largest holds 2",
                    "32 bits: 121 buckets for 121 cells, the largest holds 1")),
    ("novelty.py", ("untrained : left 1.84e-02, right 1.92e-02, right / left 1.04",
                    "10 steps on the left room : left 3.15e-03, right 4.39e-03, right / left 1.4",
                    "100 steps on the left room : left 5.60e-05, right 1.30e-03, right / left 23.3",
                    "300 steps on the left room : left 5.15e-06, right 1.38e-03, right / left 268",
                    "then 300 steps on both : left 2.57e-06, right 1.09e-06, right / left 0.422")),
    ("no_credit.py", ("N 2: 22 of 100 seeds rewarded within 5,000 episodes", "N 3: 8 of 100",
                      "N 5: 1 of 100", "N 10: 1 of 100")),
]
SLOW = [
    ("epsilons.py", ("eps 0.1: mean 17803.5 episodes, 50 seeds capped; (2 / eps)^N = 3,200,000",
                     "eps 0.5: mean 307.3 episodes, 0 seeds capped; (2 / eps)^N = 1,024",
                     "eps 1.0: mean 34.1 episodes, 0 seeds capped; (2 / eps)^N = 32")),
    ("step_size.py", ("mean of targets , beta 0.01: 100 of 100 seeds paid; first paid episode, median 799; episodes "
                      "2,801-3,000 paid 9.4%",
                      "mean of targets , beta 0.1: 100 of 100 seeds paid; first paid episode, median 678",
                      "step at least 0.1 , beta 0.01: 100 of 100 seeds paid; first paid episode, median 902; episodes "
                      "2,801-3,000 paid 100.0%",
                      "step at least 0.1 , beta 0.1: 100 of 100 seeds paid; first paid episode, median 733; episodes "
                      "2,801-3,000 paid 99.8%",
                      "step at least 0.5 , beta 0.01: 100 of 100 seeds paid; first paid episode, median 419",
                      "step at least 0.5 , beta 0.1: 100 of 100 seeds paid; first paid episode, median 409")),
    ("episode_end.py", ("cut at the goal (s06) : first goal at [20416, 22208, 15632]; goals in the last 10 batches "
                        "[277, 234, 391]; right room 53%, 55%, 54%",
                        "cut at every episode end : first goal at [18544, 41504, 22336]; goals in the last 10 batches "
                        "[4, 83, 237]; right room 8%, 15%, 19%",
                        "never cut : first goal at [20416, 22208, 15632]; goals in the last 10 batches [739, 730, 738]; "
                        "right room 43%, 45%, 44%")),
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


@pytest.mark.reference
def test_weekend():
    out = run("weekend.py")
    for text in ("N 20: random play p = 9.54e-07, mean 1.049e+06, median 7.268e+05",
                 "N 30: random play p = 9.31e-10, mean 1.074e+09, median 7.443e+08; epsilon-greedy 0.1 mean 1.07e+39, "
                 "0.5 1.15e+18", "mean 4168 (4,096)",
                 "means [ 17.9 94.7 289.6 661. 1248.8 2216.3 5333.6 10957.9]; fit on N 5-30: 0.214 N^2.69, predicting "
                 "4374 and 7973 at 40 and 50; slope on N 30-50: 3.13",
                 "means / pairs [0.6 0.86 1.21 1.57 1.92 2.38 3.25 4.3 ]", "N 30: 2^N / (count fit) = 5.32e+05",
                 "N 100: 2^N / (count fit) = 2.46e+25", "untried credit at row 0 with beta 0.1: 3.0"):
        assert text in out, text
    rate = float(re.search(r"([\d.e+]+) seed-episodes a second", out).group(1))
    assert 3e5 < rate < 1e7
    n = float(re.search(r"crosses a day of one core at 2\^N = [\d.e+]+: N = ([\d.]+)", out).group(1))
    assert 34 < n < 40
    days = [int(x) for x in re.findall(r"a day at N = (\d+)", out)]
    assert len(days) == 3 and days[1] < days[2] < days[0] and 500 < days[1] and days[0] < 1600


def test_hand_numbers():
    import math
    assert round(math.sqrt(1 - 1 / 16) * 16, 1) == 15.5 and round(math.sqrt(1 - 2**-10) * 1024, 1) == 1023.5
    assert round(1024 / 2000**0.5) == 23 and round((1024 - 987.1) / 23, 1) == 1.6
    assert round(1 - math.exp(-0.1), 3) == 0.095 and round(math.exp(-3), 3) == 0.050
    assert round(2 * 0.01 * 400**0.5, 1) == 0.4 and 4**5 == 1024
    assert round(100 / 4) == 25 and 100 / 8 == 12.5
    assert 8 + 4 == 12 and round(20_480 / 26) == 788 and "20\\,480/26 \\approx 788" in SOL
    assert round(2**30 / 1.25e6) == 859 and round(2**40 / 1.25e6 / 86400) == 10
    assert round(1118 / 806, 1) == 1.4 and round(0.1 / 30, 4) == 0.0033
    assert "$N = 1\\,118$ with $k = 2.69$, 806 with $k = 3.13$" in SOL
