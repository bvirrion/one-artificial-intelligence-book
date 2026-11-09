"""The numbers the solutions quote, recomputed by their scripts."""
import math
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
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("ucb_hand.py", ("a: mean 0.600 + sqrt(2 ln 8 / 5) = 1.512", "b: mean 0.500 + sqrt(2 ln 8 / 2) = 1.942",
                     "c: mean 0.500 + sqrt(2 ln 8 / 1) = 2.539")),
    ("crash.py", ("10 iterations: plays 2", "100 iterations: ValueError: max() arg is an empty sequence",
                  "1000 iterations: ValueError: max() arg is an empty sequence")),
    ("trap_line.py", ("a line of best play from O's 3: [3, 0, 0, 0, 0, 1, 4, 1, 1, 2, 2], 11 moves; winner O",
                      "O wins 18.1%, X 65.1%, draws 16.8%",
                      "X 0: O wins by [0, 1, 4]; X 1: O wins by [4]; X 2: O wins by [2]; X 4: O wins by [1]")),
    ("weekend.py", ("n = 8: a 1.512, b 1.942, c 2.539; picks c", "n = 9: a 1.537, b 1.982, c 1.732; picks b",
                    "n = 10: a 1.560, b 1.906, c 1.767; picks b", "after: a 3.0/5, b 2.5/4, c 0.5/2",
                    "ln 1000 = 6.908; the best child's width sqrt(2 ln n / 290) = 0.218",
                    "move 1: gap 0.098; predicted 138 visits, seen 140; 2 ln n / gap^2 = 1427; "
                    "8 ln n / gap^2 + 1 + pi^2 / 3 = 5712",
                    "move 3: gap 0.109; predicted 129 visits, seen 131", "move 5: gap 0.189; predicted 83 visits, seen 84",
                    "move 7: gap 0.208; predicted 76 visits, seen 78",
                    "1000 iterations take about 0.13 s", "1000 iterations take about 0.38 s",
                    "at n = 1000: 2 ln n = 13.8, a child of gap 0.1 gets about 1382 visits, a share of 1.382",
                    "at n = 10000: 2 ln n = 18.4, a child of gap 0.1 gets about 1842 visits, a share of 0.184",
                    "at n = 100000: 2 ln n = 23.0, a child of gap 0.1 gets about 2303 visits, a share of 0.023")),
]
SLOW = [
    ("sign_flip.py", ("visits 1:88 (0.528) 2:75 (0.493) 3:97 (0.541) 5:332 (0.720) 6:67 (0.470) 7:341 (0.721); plays 7",
                      "against random, 1000 iterations: won 1, drew 9, lost 90 of 100")),
    ("max_child.py", ("30 iterations: worse than the best in 27% by most visits, 27% by highest mean",
                      "100 iterations: worse than the best in 15% by most visits, 13% by highest mean",
                      "1000 iterations: worse than the best in 0% by most visits, 0% by highest mean")),
    ("reuse.py", ("87 moves: the subtree after our move and the reply already holds a median of 61 iterations of 1000 "
                  "(mean 74, largest 233)",)),
    ("more_iterations.py", ("MCTS 1000 iterations against the solver: won 0, drew 97, lost 3 of 100",
                            "MCTS 3000 iterations against the solver: won 0, drew 100, lost 0 of 100")),
    ("smart_playouts.py", ("MCTS at 1000 iterations worse than the best in 28% of 40 one-ply win check : about",
                           "MCTS at 1000 iterations worse than the best in 35% of 40")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_training_exercises(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    assert round(0.97**100, 3) == 0.048 and round(1 - 0.99**300, 2) == 0.95
    assert round(math.log(8), 3) == 2.079
