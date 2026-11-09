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
    ("shift.py", ("true w + -1.00: [-1.1 -1.3 -2. ]: explains all 20: False",
                  "true w + -0.10: [-0.2 -0.4 -1.1]: explains all 20: False",
                  "true w + +0.05: [-0.05 -0.25 -0.95]: explains all 20: False",
                  "true w + +0.10: [ 0. -0.2 -0.9]: explains all 20: False",
                  "true w + +1.00: [0.9 0.7 0. ]: explains all 20: False")),
    ("uniform_paths.py", ("random walk (uniform actions) : counts [10.139 11.683 5.612], sum 27.43",
                          "maximum entropy at w = 0 : counts [10.925 12.914 6.159], sum 30.00",
                          "P(down) at t = 0: 2.2e-18, at t = 28: 0.0769",
                          "P(down) at t = 0: 2.5e-01, at t = 28: 0.2500",
                          "[218.5 258.28 123.19]")),
    ("shift_rhat.py", ("constant 0.0: loss on 25 against 25 steps 1.3083; on 25 against 20 steps 1.2007",
                       "constant 0.5: loss on 25 against 25 steps 1.3083; on 25 against 20 steps 1.4427",
                       "constant 3.0: loss on 25 against 25 steps 1.3083; on 25 against 20 steps 1.1828")),
    ("gradient_check.py", ("log-likelihood -41.412; expert minus model [ -5.925 -10.4641 -6.0093]; "
                           "finite differences [ -5.925 -10.4641 -6.0093]",
                           "log-likelihood -33.878; expert minus model [-10.8883 -9.5129 -1.9916]; "
                           "finite differences [-10.8883 -9.5129 -1.9916]",
                           "log-likelihood -8.726; expert minus model [-19.6363 0.2062 -0.0135]; "
                           "finite differences [-19.6363 0.2062 -0.0135]")),
    ("unnormalised.py", ("step 0: w [0. 0. 0.], gap [-213.499 -255.831 -123.035]",
                         "step 2000: w [-18748.78 -18746.38 -14757.24], gap [-41.47 -52.08 -36.85]")),
    ("weekend.py", ("true w: return of A -0.40, of B -0.60", "w = (-0.2, -0.3, -1): return of A -0.80, of B -0.60",
                    "P(A) under the true w 0.5498; observed counts [2.8 0.6 0. ], model [2.199 0.9 0. ], "
                    "gradient [ 0.601 -0.3 0. ]", "log(7/3) = 0.8473",
                    "sums 3 and 1: P(first) 0.8808; with epsilon 0.1 0.8427",
                    "loss if the rater chose the second: 1.850 with epsilon, 2.127 without",
                    "sums differ by 10: 2.995 with epsilon, 10.000 without; the bound -log 0.05 = 2.996",
                    "r^ doubled: P(first) 0.9820", "of 25 and 20 steps: 0.9890",
                    "l1 norm of the gap at step 2000: 0.032; under the true w: 0.026",
                    "expert minus random walk: [-5.14 -9.23 -5.46], l1 19.83, under the true w 8.743, under w = 0 0.000, "
                    "under w = sign(gap) = (-1, -1, -1) 19.83")),
]
SLOW = [
    ("noisy_demos.py", ("beta 1.0: demos reach the goal 1%; recovered w [ 0.08 -0.1 -0.82]",
                        "beta 3.0: demos reach the goal 2%; recovered w [ 0.62 0.04 -2.23]",
                        "beta 10.0: demos reach the goal 31%; recovered w [-1.01 -2.95 -7.39]")),
    ("demo_count.py", ("2 demos: w in road units [-1. -1.97 -3.02]; on maps 1 and 2: reaches 100%, return -1.58, "
                       "reaches 100%, return -1.85",
                       "5 demos: w in road units [-1. -2.48 -6.64]; on maps 1 and 2: reaches 100%, return -1.56, "
                       "reaches 100%, return -1.79",
                       "20 demos: w in road units [-1. -2.4 -8.38]",
                       "60 demos: w in road units [-1. -2.4 -7.15]; on maps 1 and 2: reaches 100%, return -1.56, "
                       "reaches 100%, return -1.79")),
    ("rater_error.py", ("rater error 0.0, epsilon 0.1: held-out pairs ordered as the truth 99.0%, correlation with the "
                        "true reward 0.916",
                        "rater error 0.0, epsilon 0.0: held-out pairs ordered as the truth 99.0%, correlation with the "
                        "true reward 0.899",
                        "rater error 0.1, epsilon 0.1: held-out pairs ordered as the truth 99.0%, correlation with the "
                        "true reward 0.915",
                        "rater error 0.1, epsilon 0.0: held-out pairs ordered as the truth 99.0%, correlation with the "
                        "true reward 0.866",
                        "rater error 0.3, epsilon 0.1: held-out pairs ordered as the truth 98.0%, correlation with the "
                        "true reward 0.890",
                        "rater error 0.3, epsilon 0.0: held-out pairs ordered as the truth 96.0%, correlation with the "
                        "true reward 0.636")),
    ("active.py", ("random seed 0: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 93.4%",
                   "random seed 1: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 93.9%",
                   "random seed 2: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 93.4%",
                   "disagreement seed 0: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 96.7%",
                   "disagreement seed 1: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 96.7%",
                   "disagreement seed 2: trained on 200 pairs, 150 of them chosen; the three models' held-out accuracy 96.3%")),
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


def test_hand_numbers_of_the_weekend_problem():
    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    assert round(sigmoid(0.2), 4) == 0.5498 and round(0.7 * 4 - sigmoid(0.2) * 4, 3) == 0.601
    assert round(-0.1 * -0.002 - 0.3 * -0.006 - 1.0 * -0.024, 3) == 0.026 and round(3 * 0.026, 3) == 0.078
    assert round(-0.1 * (5 - 10.139) - 0.3 * (2.45 - 11.683) - (0.15 - 5.612), 3) == 8.746
    assert round(-1.385 + 10.130, 3) == 8.745
    assert round(5.14 + 9.23 + 5.46, 2) == 19.83 and 12 + 1 == 13 and round(1 / 13, 4) == 0.0769
