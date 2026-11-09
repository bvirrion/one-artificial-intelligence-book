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
    ("closed_form.py", ("T = 10: closed form 0.534, the step's sum 0.534, eps T^2 / 2 = 0.5",
                        "T = 100: closed form 37.237, the step's sum 37.237, eps T^2 / 2 = 50.0",
                        "T = 1000: closed form 901.004, the step's sum 901.004, eps T^2 / 2 = 5000.0")),
]
SLOW = [
    ("leak.py", ("held out by lap : mean squared error 4.32e-06, within 0.02 on 99.93%",
                 "held out by frame: mean squared error 4.73e-06, within 0.02 on 99.97%")),
    ("raw_inputs.py", ("raw inputs: off the road on 0 of 20 roads", "offset 0.05 m on a straight road: -0.049",
                       "offset 0.20 m on a straight road: -0.201", "offset 0.40 m on a straight road: -0.398")),
    ("recover.py", ("offset 0.2 m, heading 0.0 rad: off the road on 0; back within 2 cm after 38 to 44 steps",
                    "offset 0.9 m, heading 0.2 rad: off the road on 0; back within 2 cm after 61 to 66 steps",
                    "offset 0.9 m, heading 0.5 rad: off the road on 6; back within 2 cm after 64 to 70 steps")),
    ("own_labels.py", ("cloning 24000 pairs; off on 9 of 20; error on its labels 4.3e-06, against the expert 4.3e-06",
                       "iteration 1 29656 pairs; off on 0 of 20; error on its labels 2.6e-05, against the expert 7.2e-04",
                       "iteration 2 35656 pairs; off on 1 of 20; error on its labels 6.9e-06, against the expert 5.9e-04",
                       "iteration 3 41656 pairs; off on 19 of 20; error on its labels 1.9e-05, against the expert 5.3e-04; "
                       "turns -0.024 -0.056 -0.086 -0.097")),
    ("noisy_labels.py", ("noise 0.05, executed turns as labels: off the road on 7 of 20; turn at 0.05 and 0.2 m: -0.042 -0.068",
                         "noise 0.10, executed turns as labels: off the road on 0 of 20; turn at 0.05 and 0.2 m: -0.050 -0.097",
                         "noise 0.20, executed turns as labels: off the road on 0 of 20; turn at 0.05 and 0.2 m: -0.060 -0.176")),
    ("big_noise.py", ("noise 0.5: demonstrations off the road on 0 of 40, 24000 pairs; clone off on 0 of 20",
                      "noise 1.0: demonstrations off the road on 1 of 40, 23684 pairs; clone off on 0 of 20",
                      "noise 2.0: demonstrations off the road on 39 of 40, 7778 pairs; clone off on 0 of 20")),
    ("rock_dagger.py", ("cloning, 24000 labels: crashes on 20 of 20", "DAgger iteration 1, 27219 labels: crashes on 12 of 20",
                        "DAgger iteration 2, 31988 labels: crashes on 14 of 20",
                        "DAgger iteration 3, 35002 labels: crashes on 16 of 20")),
    ("sample_modes.py", ("rock 80 steps ahead: weights 1.00 0.00, means +0.035 -0.012",
                         "rock 60 steps ahead: weights 1.00 0.00, means +0.075 -0.011",
                         "rock 30 steps ahead: weights 1.00 0.00, means +0.138 -0.007",
                         "a mode drawn at every step: crashes on 0 of 20; passes left 0, right 20")),
    ("weekend.py", ("cloning, 4 laps [13, 11, 17, 18, 13], in all 72 of 100", "cloning 2 laps + DAgger [0, 0, 0, 0, 0], in all 0 of 100",
                    "noise 0.1, 4 laps [0, 0, 0, 0, 0], in all 0 of 100",
                    "noise 0.1, 2 laps + DAgger [0, 0, 0, 0, 0], in all 0 of 100")),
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
    def clone(eps, t):
        return t - (1 - eps) * (1 - (1 - eps) ** t) / eps

    assert round(clone(0.001, 100), 3) == 4.887 and round(clone(0.001, 100) / 0.1, 1) == 48.9
    assert round(clone(0.01, 1000), 1) == 901.0 and round(clone(0.01, 1000) / 10, 1) == 90.1
    assert round(1 - 0.83 ** (1 / 100), 5) == 0.00186 and round(1 - 0.5 ** (1 / 2000), 5) == 0.00035
    assert round(4 / 6000 * 2000**2) == 2667
    assert round(1 - 0.05 ** (1 / 100), 3) == 0.030
    assert math.isclose(0.01 * 1000**2, 10_000) and math.isclose(0.01 * 1000, 10)
    assert round(5.3e-4 / 1.9e-5) == 28 and round(5.9e-4 / 6.9e-6) == 86 and round(7.2e-4 / 2.6e-5) == 28
