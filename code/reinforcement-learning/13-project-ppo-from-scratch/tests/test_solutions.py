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
    ("explained.py", ("exact explained variance 1.00", "the mean explained variance 0.00",
                      "reversed explained variance -3.00", "exact + 10 explained variance 1.00")),
    ("updates.py", ("rollouts 292, optimiser steps 4672", "annealed: 0.586")),
    ("weekend.py", ("A = +1: L at r = 0.7, 1.0, 1.3: +0.70 +1.00 +1.20", "A = -1: L at r = 0.7, 1.0, 1.3: -0.80 -1.00 -1.30",
                    "clip fraction 0.375, approximate KL 0.0143",
                    "no end deltas 1.0940 1.0930 1.0920; advantages 3.0879 2.1200 1.0920",
                    "a fall at the second step deltas 1.0940 0.4000 1.0920; advantages 1.4702 0.4000 1.0920",
                    "a time limit at the second step deltas 1.0940 1.1425 1.0920; advantages 2.1685 1.1425 1.0920",
                    "value of 500 steps of reward 1: 99.34; scaled by 1 - gamma: 0.9934",
                    "picks one action with p = 0.915", "q = 0.535: 0.0025", "q = 0.55: 0.0050",
                    "after 146 of 292 rollouts: 0.000125", "probability 0.9885", "probability 0.9298",
                    "probability 0.1673", "probability 0.0547", "n = 14, m = 12: 0.9699 and 0.0398")),
]
CACHED = [  # read the acceptance and ablation runs from .lab-cache; slow only if the cache is cold
    ("trunc_bias.py", ("value at t = 0: 99.34; at t = 450: 39.50; mean over t: 80.33",
                       "right critic at the start, 10 seeds: 100.2 to 100.7, median 100.4",
                       "time limit as a fall critic at the start, 10 seeds: 83.9 to 90.7, median 85.8")),
    ("one_seed.py", ("reward scale -29.3 to 37.2; 6 of 10 worse; median -11.6",
                     "Adam eps 1e-5 -76.8 to 47.5; 4 of 10 worse; median 16.2",
                     "GAE (lambda = 1) 0.9 to 53.9; 0 of 10 worse; median 25.5",
                     "clipping -65.0 to 34.8; 5 of 10 worse; median 3.9",
                     "lr annealing -64.6 to 29.9; 5 of 10 worse; median 0.2",
                     "gradient clip -26.5 to 46.5; 5 of 10 worse; median 1.0",
                     "minibatches -93.5 to -28.2; 10 of 10 worse; median -42.5",
                     "epochs -68.7 to -13.7; 10 of 10 worse; median -37.8")),
]
SLOW = [
    ("undetached.py", ("right P(good arm) 0.670 approx KL 0.0546 clip fraction 0.875",
                       "detached P(good arm) 0.997 approx KL 0.0000 clip fraction 0.000",
                       "not detached P(good arm) 0.500 approx KL 0.0000 clip fraction 0.000")),
    ("stale_targets.py", ("seed 0: greedy 500.0 critic 100.8 against 99.3 explained variance at the end 0.56",
                          "seed 1: greedy 499.3 critic 100.3 against 99.3 explained variance at the end 0.43",
                          "seed 2: greedy 500.0 critic 100.3 against 99.3 explained variance at the end -1.86")),
    ("anneal_keyed.py", ("seed 0: greedy 498.8; during training 472 259 405 500 500 494 494 494 494 494 494",
                         "seed 1: greedy 496.1", "seed 2: greedy 500.0")),
    ("eval_norm.py", ("seed 0: training statistics -142.3 fresh ones -1195.7 fresh, updated as it plays -1316.5 "
                      "training ones, updated -142.3",
                      "seed 1: training statistics -173.5 fresh ones -891.8 fresh, updated as it plays -1259.6",
                      "seed 2: training statistics -173.5 fresh ones -1414.7 fresh, updated as it plays -1417.4 "
                      "training ones, updated -173.2")),
]


@pytest.mark.parametrize(("script", "expected"), FAST)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), CACHED + SLOW)
def test_training_exercises(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
