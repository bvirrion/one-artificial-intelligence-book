"""The numbers the solutions quote, recomputed by their scripts. Timings are not checked: they are the laptop's."""
import os
import re
import subprocess
import sys
from math import sqrt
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
    ("record_noise.py", ("loss rate 0.531; independent games: standard deviation 3.2 losses in 40",
                         "chance of more than 30 losses: 0.001; of at most 15: 0.0342",
                         "from 12 to 33, standard deviation 9.1")),
]
SLOW = [
    ("count.py", ("positions reachable, the empty board included: 3,945,711; of them finished games: 845,332",)),
    ("opening.py", ("values of the first move, column 0 to 4: {0: -1, 1: 0, 2: 0, 3: 0, 4: -1}",
                    "seed 0: the net alone opens in column 1, with search in column 4",
                    "seed 1: the net alone opens in column 3, with search in column 3",
                    "seed 2: the net alone opens in column 3, with search in column 3",
                    "priors {0: 0.04, 1: 0.728, 2: 0.046, 3: 0.054, 4: 0.132}",
                    "50 simulations: visits {0: 1, 1: 19, 2: 1, 3: 1, 4: 27} mean value for the first player "
                    "{0: -0.87, 1: -0.15, 2: -0.54, 3: -0.71, 4: 0.22}",
                    "800 simulations: visits {0: 1, 1: 115, 2: 2, 3: 2, 4: 679}",
                    "as first player won, drawn, lost [0, 0, 20]; as second [0, 12, 8]")),
    ("own_games.py", ("net alone: 54% on random play, 77% on strong play, 64% on own games",
                      "net + 50 : 65% on random play, 72% on strong play, 66% on own games")),
    ("more_sims.py", ("50 simulations: move accuracy 72% strong; against the solver won 0, drawn 12, lost 28",
                      "200 simulations: move accuracy 78% strong; against the solver won 0, drawn 16, lost 24",
                      "800 simulations: move accuracy 82% strong; against the solver won 0, drawn 16, lost 24")),
    ("distinct.py", ("solver at random among the best: 22 distinct games of 40; won, drawn, lost (0, 12, 28)",
                     "solver always the first best : 2 distinct games of 40; won, drawn, lost (0, 20, 20)")),
    ("scale.py", ("3,033,075 positions stored", "7 x 6 has 1,148,585 times the positions of 5 x 4",
                  "5 x 4: about 19 moves a game", "7 x 6: about 39 moves a game")),
    ("batching.py", ("1 threads, batch 1, timeout None:", "11689 batches")),
    ("weekend.py", ("1119 positions in 60 games, 18.65 a game",
                    "6610 of 8750 simulations evaluate a leaf with the net: 24% end in a finished game",
                    "10 x 300: 5,595 positions an iteration, 27,975 in the window; each used about 2.3 times; "
                    "smallest step of pi 1/9",
                    "25 x 120: 2,238 positions an iteration, 11,190 in the window; each used about 5.7 times",
                    "50 x 60: 1,119 positions an iteration, 5,595 in the window; each used about 11.4 times",
                    "100 x 30: 560 positions an iteration, 2,798 in the window; each used about 22.9 times; "
                    "smallest step of pi 1/99",
                    "10 simulations x 30 games: predicted", "524 positions, 17.5 a game",
                    "3 seeds a split: standard error of a difference of two means 0.036 (seed-to-seed standard "
                    "deviation 0.044)", "5 seeds a split: standard error of a difference of two means 0.028",
                    "10 seeds a split: standard error of a difference of two means 0.019",
                    "five seeds of four splits at about 7 minutes a run: 140 minutes")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_exercises_on_the_trained_nets(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    assert 3_945_711 - 3_033_075 == 912_636 and "about 913\\,000" in SOL
    assert 1119 * 50 == 55_950 and round(55_950 / 8, -3) == 7_000
    assert round(60 * 1119 / 60 * 50 / 5648, 1) == 9.9
    assert round(200 * 50 + 40 * 1119 / 60 / 2 * 50 + 400, -1) == 29_050
    assert round(39 * 50 * 64 / 5648) == 22 and round(90 / 22) == 4 and 4 * 39 * 5 == 780
    assert round(60 * 39 * 50 * 64 / 5648, -1) == 1330
    assert 2 * (0.044 / 0.04) ** 2 < 2.5 and round(2 * (0.044 / 0.04) ** 2, 1) == 2.4
    assert round(sqrt(40 * 0.531 * 0.469), 1) == 3.2
    assert [round(100 * (0.99 / t - 1)) for t in (0.83, 0.71, 0.67, 0.72)] == [19, 39, 48, 38]
