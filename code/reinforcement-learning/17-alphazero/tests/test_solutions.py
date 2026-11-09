"""The numbers the solutions quote, recomputed by their scripts."""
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
    ("puct_hand.py", ("a: Q +0.10 + U = 1.5 x 0.60 x sqrt(20) / (1 + 12) = 0.310; score +0.410", "score +0.587",
                      "score -0.165", "mean: b b b b b b b b a b", "{'a': 13, 'b': 15, 'c': 1}")),
    ("temperature.py", ("tau 2.00: 0.371 0.263 0.214 0.152", "tau 1.00: 0.500 0.250 0.167 0.083",
                        "tau 0.50: 0.720 0.180 0.080 0.020", "tau 0.25: 0.930 0.058 0.011 0.001")),
    ("weekend.py", ("selection 1: scores a +0.600 b +0.450 c +0.300 d +0.150; picks a",
                    "selection 2: scores a +0.424 b +0.636 c +0.424 d +0.212; picks b",
                    "selection 3: scores a +0.520 b +0.890 c +0.520 d +0.260; picks b",
                    "first eight selections: a b b b b a c b ; visits {'a': 2, 'b': 5, 'c': 1, 'd': 0}",
                    "within eight: 0.19, at selection 7", "p = [0.665 0.245 0.09 ]; value term (z - v)^2 = 0.640; "
                    "policy term -pi . log p = 0.708; its gradient in the logits p - pi = [-0.035 -0.055 0.09 ]",
                    "the entropy of pi: 0.611", "search helps: E_prior[q] = -0.250, E_visits[q] = +0.400",
                    "search hurts: E_prior[q] = +0.300, E_visits[q] = -0.500, difference -0.800")),
]
SLOW = [
    ("raw_accuracy.py", ("noise and sampling: top move = most visited on 87% of 346 own positions; worse than the best "
                         "on 18%", "neither : top move = most visited on 100% of 360 own positions; worse than the best "
                         "on 58%")),
    ("value_sign.py", ("z for the mover : losses 0.189 1.258 at iteration 1, 0.059 0.888 at 20; wrong in 18% raw, 9% "
                       "with search; value sign right on 86% of 56", "z for the other player: losses 0.214 1.265 at "
                       "iteration 1, 0.158 0.772 at 20; wrong in 47% raw, 39% with search; value sign right on 36%")),
    ("unmasked.py", ("masked random net : a softmax over all nine cells puts 0.66", "masked trained net: a softmax "
                     "over all nine cells puts 1.00", "unmasked trained net: a softmax over all nine cells puts 1.00",
                     "unmasked: wrong in 16% raw, 7% with search")),
    ("window.py", ("window 1: wrong in 29% 31% 32% 31% raw at iterations 5, 10, 15, 20; 20% 13% 16% 15% with search",
                   "window 5: wrong in 33% 22% 21% 18% raw at iterations 5, 10, 15, 20; 11% 11% 5% 9% with search",
                   "window 20: wrong in 33% 24% 23% 21% raw at iterations 5, 10, 15, 20; 11% 10% 11% 9% with search")),
    ("symmetry.py", ("eight symmetries: wrong in 12% 14% 12% 12% raw at iterations 5, 10, 15, 20; 5% 6% 4% 13% with "
                     "search",)),
    ("budget.py", ("0 simulations: wrong in 18% of 100; against the solver won, drawn, lost (0, 91, 9)",
                   "10 simulations: wrong in 13% of 100; against the solver won, drawn, lost (0, 84, 16)",
                   "25 simulations: wrong in 10% of 100; against the solver won, drawn, lost (0, 92, 8)",
                   "50 simulations: wrong in 9% of 100; against the solver won, drawn, lost (0, 88, 12)",
                   "100 simulations: wrong in 6% of 100; against the solver won, drawn, lost (0, 89, 11)",
                   "200 simulations: wrong in 5% of 100; against the solver won, drawn, lost (0, 92, 8)",
                   "400 simulations: wrong in 4% of 100; against the solver won, drawn, lost (0, 96, 4)")),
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
    assert round((0.18 / 0.04**2) * 4) == 450  # n for two standard deviations of the difference of 8% and 12%
    assert round((100 * 0.1 * 0.9) ** 0.5) == 3
