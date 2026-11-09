"""The numbers the solutions quote, recomputed by their scripts."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


FAST = [
    ("share.py", ("next obs, raw inputs (s01): share of the next obs [1.4 2. 0.7]%; share of the change [10.5 10.3 4.6]%",
                  "change, standardised (s02): share of the next obs [0.2 0.4 0.6]%; share of the change [1.6 1.8 4.2]%")),
    ("cem_hand.py", ("round 1 scores: -6.25 -2.25 -0.64 -0.04 -0.01 -0.81", "new mean 0.700, new std 0.374",
                     "round 2 samples: 0.326 0.700 1.074 1.448 0.513 0.887", "new mean 0.887, new std 0.153",
                     "best of the 12 samples: 1.074, f = -0.006; the final mean: 0.887, f = -0.013")),
    ("dyna_count.py", ("n = 0: 4760 real steps, 4760 updates", "n = 5: 1343 real steps, 8058 updates; 28%",
                       "n = 50: 1102 real steps, 56202 updates; 23% of the real steps of n = 0, 11.8 times its updates")),
    ("value_equivalent.py", ("right next cell on 20% of the 10 moves",
                             "rewards (1.0, 1.0): true Q of the inner cells [1. 0.9 0.81 0.9 1. ]; mirrored [1. 0.9 0.81 "
                             "0.9 1. ]; greedy moves [0 0 0 1 1] against [0 0 0 1 1]",
                             "rewards (1.0, 0.5): true Q of the inner cells [1. 0.9 0.81 0.729 0.656]; mirrored [1. "
                             "0.729 0.81 0.9 0.656]; greedy moves [0 0 0 0 0] against [0 1 0 1 0]")),
    ("weekend.py", ("L = 0.9: bound after 1, 5, 20, 100 steps: 0.050 0.205 0.439 0.500 ; limit 0.500",
                    "L = 1.0: bound after 1, 5, 20, 100 steps: 0.050 0.250 1.000 5.000",
                    "L = 1.1: bound after 1, 5, 20, 100 steps: 0.050 0.305 2.864 6889.806",
                    "gap after 1, 5, 20, 100 steps: 0.050 0.205 0.439 0.500",
                    "upright: Jacobian [[1.0375, 0.05], [0.75, 1.0]]; eigenvalues [1.213 0.824]",
                    "spectral norm 1.478", "hanging: Jacobian [[0.9625, 0.05], [-0.75, 1.0]]; eigenvalues "
                    "[0.981+0.193j 0.981-0.193j]; |eigenvalues| [1. 1.]; spectral norm 1.410",
                    "k = 5: bound 0.2531 (in degrees 14.5); with the growth 1.213 of the upright eigenvalue 8.748",
                    "k = 10: bound 2.036 (in degrees 116.7)", "eigenvalue 31.72 degrees",
                    "k = 15: bound 14.59 (in degrees 836.2); with the growth 1.213 of the upright eigenvalue 92.05",
                    "(in degrees 2.931e+05)", "eigenvalue 1759 degrees", "(in degrees 2.172e+17)", "1.309e+09 degrees",
                    "L = 1.478: the bound first exceeds pi at k = 12", "L = 1.213: the bound first exceeds pi at k = 19")),
]
SLOW = [
    ("wrap.py", ("angle error, mean over 2000 test steps: 13.80 degrees; median 2.13",
                 "steps that cross the wrap: 99 (5.0%); their mean error 126.3 degrees; the others' 7.94",
                 "crossing steps 105.8 degrees")),
    ("standardise.py", ("next obs from raw inputs: error [0.0142 0.0117 0.0225]; share of the change [0.13 0.101 0.048]",
                        "share of the change [0.05 0.048 0.072]", "share of the change [0.061 0.049 0.047]",
                        "share of the change [0.019 0.015 0.04 ]")),
    ("mean_members.py", ("one model : mean return -618.3; imagined -33.0, got -47.0; over by more than 20 in 27%",
                         "mean of members: mean return -1027.9; imagined -67.4, got -77.2; over by more than 20 in 18%",
                         "worst member : mean return -1003.1; imagined -71.6, got -75.1; over by more than 20 in 0%")),
    ("horizon.py", ("horizon 5, true dynamics: mean return -864.5", "horizon 5, learnt model : mean return -888.1",
                    "horizon 15, true dynamics: mean return -142.7", "horizon 15, learnt model : mean return -142.8",
                    "horizon 30, true dynamics: mean return -188.6", "horizon 30, learnt model : mean return -165.8",
                    "horizon 60, true dynamics: mean return -212.0", "horizon 60, learnt model : mean return -210.1")),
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
    gamma = 0.9
    assert abs(sum(gamma**k * k for k in range(1, 2000)) - gamma / (1 - gamma) ** 2) < 1e-9  # the discounted sum of k
    assert abs(0.9625 + 0.05 * 0.75 - 1.0) < 1e-12  # the determinant at the bottom
    assert round(1102 * 51 / 4760, 1) == 11.8
    assert np.isclose(np.degrees(0.02), 1.146, atol=1e-3)
