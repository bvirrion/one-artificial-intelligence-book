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
    ("controller_starts.py", ("returns: -0.2 -127.4 -122.5 -114.6 -353.3 -282.2 -121.4 -293.0 -125.7 -236.4",
                              "mean -177.7")),
    ("squash_by_hand.py", ("a = tanh(u) = 0.4621", "log mu(u) = -1.0439; log(1 - tanh^2 u) = -0.2402; log pi(a) = -0.8037")),
    ("target_std.py", ("largest entropy 0.6772 at std 0.794; log 2 = 0.6931",
                       "target -1.0: std 0.0897 at mean 0 (a Gaussian of that std has entropy -0.9920)",
                       "target -2.0: std 0.0328 at mean 0 (a Gaussian of that std has entropy -1.9989)")),
    ("dpg_check.py", ("true gradient -2 (theta - 2) = 2.000", "deterministic : mean 2.001, sd 0.275",
                      "score, sigma 1.00: mean 1.985, sd 0.870", "score, sigma 0.10: mean 2.140, sd 3.980",
                      "score, sigma 0.01: mean 3.259, sd 39.650")),
    ("weekend.py", ("u = 1.0: tanh 0.7616, log(1 - tanh^2) -0.8676, stable -0.8676", "u = 2.0: tanh 0.9640, log(1 - tanh^2) -2.6500",
                    "std 0.5: H(u) 0.7258, E log(1 - tanh^2 u) -0.2258, H(a) 0.5000",
                    "std 1.0: H(u) 1.4189, E log(1 - tanh^2 u) -0.7491, H(a) 0.6698",
                    "std 2.0: H(u) 2.1121, E log(1 - tanh^2 u) -2.1133, H(a) -0.0012",
                    "SAC [-12.781 -0.2 ], TD3 [-12.88 -0.2 ], one critic [-10.9 -0.2]",
                    "squared error of a critic at [-11. -1.]: 1.9060",
                    "u = -1.0: a -0.7616, log mu -3.1058, log pi(a) -2.2382", "u = 0.0: a 0.0000, log mu -0.3058, log pi(a) -0.3058",
                    "u = 1.5: a 0.9051, log mu -3.6058, log pi(a) -1.8949",
                    "density at a = 0.9: formula 0.1649, 4,000,000 samples 0.1658")),
]
SLOW = [
    ("no_noise.py", ("noise 0.0, seed 0: return -166.0; actions in [-1.00, 0.04], 0% at a bound",
                     "noise 0.0, seed 1: return -180.9; actions in [-0.84, -0.23]", "noise 0.0, seed 2: return -176.8; actions in [-0.97, 0.54]",
                     "noise 0.1, seed 0: return -172.9", "noise 0.1, seed 1: return -168.7", "noise 0.1, seed 2: return -169.6")),
    ("raw_angle.py", ("cos, sin, speed : -172.9 -168.7 -169.6", "raw angle, speed : -513.9 -319.9 -1002.7")),
    ("mean_target.py", ("12,000 -171.3 -33.0 -30.8 -2.3", "14,000 -171.4 -27.7 -30.4 2.7", "16,000 -170.9 -16.4 -16.6 0.2",
                        "18,000 -171.0 -31.0 -36.3 5.3", "20,000 -170.8 -30.7 -31.1 0.4", "after 10,000 steps: 1.3")),
    ("action_scale.py", ("a in the buffer : -172.9 -168.7 -169.6", "torque in the buffer : -181.0 -441.3 -174.2")),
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


def test_means_quoted_against_the_mean_target():
    out = (HERE / "outputs/s04_bias.txt").read_text(encoding="utf8").split("\n")[-6:-1]
    twin = (HERE / "outputs/s05_twin.txt").read_text(encoding="utf8").split("\n")[-6:-1]
    assert round(sum(float(line.split()[-1]) for line in out) / 5, 1) == 9.5
    assert round(sum(float(line.split()[-1]) for line in twin) / 5, 1) == -11.1


def test_hand_numbers_of_the_weekend_problem():
    import math
    u = math.atanh(0.9)
    log_mu = -0.5 * ((u - 0.2) / 0.5) ** 2 - math.log(0.5) - 0.5 * math.log(2 * math.pi)
    assert round(u, 4) == 1.4722 and round(log_mu, 4) == -3.4629
    assert round(math.log(1 - 0.81), 4) == -1.6607 and round(log_mu - math.log(0.19), 4) == -1.8021
    assert round(math.log(2) - 10 - math.log1p(math.exp(-20)), 4) * 2 == pytest.approx(-18.6137, abs=1e-4)
    assert round(0.5 * ((-11 + 12.781) ** 2 + (-1 + 0.2) ** 2), 3) == 1.906
