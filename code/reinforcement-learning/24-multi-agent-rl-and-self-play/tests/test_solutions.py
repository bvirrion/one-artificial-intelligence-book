"""The numbers the solutions quote, recomputed by their scripts. Every script runs in a few seconds."""
import os
import re
import subprocess
import sys
from fractions import Fraction as F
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


CASES = [
    ("biased_by_hand.py", ("each column's payoff to the row player against (1/4, 1/2, 1/4): [0. 0. 0.]",
                           "best response to [0.333 0.333 0.333]: rock, earning +0.333; exploitability of both playing it "
                           "0.667", "best response to [0.5 0.25 0.25]: rock, earning +0.250; exploitability of both "
                           "playing it 0.500")),
    ("kuhn_count.py", ("information sets: 6 and 6 ; pure strategies: 64 and 64",
                       "first player always bets or calls: guaranteed -0.3333",
                       "second player always bets or calls: guaranteed +0.0000")),
    ("pool.py", ("generation 0: score +0.520", "generation 1: score +0.006", "generation 2: score -0.898",
                 "generation 3: score +1.810", "best response to generation 4 earns +0.963")),
    ("decay.py", ("constant 0.1 : step 1,000: last 0.340, average 0.0045, step 10,000: last 0.641, average 0.0058, step "
                  "100,000: last 1.856, average 0.0100",
                  "0.5 / sqrt(t + 1) : step 1,000: last 0.280, average 0.0989, step 10,000: last 0.297, average 0.0292, "
                  "step 100,000: last 0.264, average 0.0066")),
    ("cfr_plus.py", ("vanilla CFR: iteration 10: average 0.1002, iteration 100: average 0.0240, iteration 1000: average "
                     "0.0067", "CFR+ : iteration 10: average 0.0727, iteration 100: average 0.0190, iteration 1000: "
                     "average 0.0011")),
    ("cooling.py", ("0.98 per play, 2,000 plays: optimal 4, middle 96, mismatched 0; A's best outer value -9.82",
                    "0.995 per play, 2,000 plays: optimal 51, middle 49",
                    "0.999 per play, 8,000 plays: optimal 100, middle 0, mismatched 0; A's best outer value +10.00",
                    "0.9995 per play, 16,000 plays: optimal 100, middle 0")),
    ("league.py", ("round 20 (40 best responses): exploitability of the main players' mixture 1.737, of the whole league "
                   "1.166", "round 40 (80 best responses): exploitability of the main players' mixture 1.025, of the "
                   "whole league 0.718", "round 60 (120 best responses): exploitability of the main players' mixture "
                   "0.921, of the whole league 0.534",
                   "PSRO, uniform (fictitious play): 1.041 after 40 best responses, 0.750 after 80 best responses, 0.619 "
                   "after 120 best responses", "PSRO, Nash (double oracle): 0.430 after 40 best responses, 0.000 after "
                   "80 best responses")),
    ("optimistic.py", ("plain : last-iterate exploitability 0.3404 at 1,000, 0.6409 at 10,000, 1.8563 at 100,000",
                       "optimistic: last-iterate exploitability 0.2344 at 1,000, 0.0380 at 10,000, 0.0000 at 100,000")),
    ("weekend.py", ("against [0.333 0.333 0.333]: row payoffs [ 0.33333333 0.33333333 -0.66666667]",
                    "against [1. 0. 0.]: row payoffs [ 0. -2. 1.]", "against [0. 0. 1.]: row payoffs [-1. 3. 0.]",
                    "equilibrium [0.5 0.1667 0.3333], value +0.0000",
                    "step 1: counts [1 0 0] and [1 0 0]; row values [ 0. -2. 1.]",
                    "step 2: counts [1 0 1] and [1 0 1]; row values [-1. 1. 1.]",
                    "step 3: counts [1 1 1] and [1 1 1]; row values [ 1. 1. -2.]",
                    "step 6: counts [4 1 1] and [4 1 1]; row values [ 1. -5. 1.]",
                    "after 6 steps: mixtures [5 1 1]/7 and [5 1 1]/7, exploitability 0.5714",
                    "row regrets [ 35.13 -112.69 2.97], column regrets [ 34.89 -113.62 5.15]",
                    "max regrets / T: 0.0351 and 0.0349, sum 0.0700; exploitability of the averages 0.0700",
                    "average policies [0.52 0.172 0.309] and [0.519 0.172 0.309]")),
]


@pytest.mark.parametrize(("script", "expected"), CASES)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    A = [[0, 2, -1], [-2, 0, 3], [1, -3, 0]]
    p = (F(1, 2), F(1, 6), F(1, 3))
    assert all(sum(p[i] * A[i][j] for i in range(3)) == 0 for j in range(3))
    qbar = (F(5, 7), F(1, 7), F(1, 7))
    row = [sum(A[i][j] * qbar[j] for j in range(3)) for i in range(3)]
    assert row == [F(1, 7), F(-1), F(2, 7)] and 2 * max(row) == F(4, 7)
    assert "$A\\bar q = (1/7)(1, -7, 2)$" in SOL and "exploitability $4/7 = 0.5714$" in SOL
    assert (0.520 + 0.006 - 0.898 + 1.810) / 4 == pytest.approx(0.3595) and "the mean is $+0.36$" in SOL
    assert round(0.0067 / 0.0011) == 6 and "six times lower at 1\\,000" in SOL
    assert (0.0 - 1 + 2) / 3 == pytest.approx(1 / 3) and -0.25 + 0.5 == 0.25
