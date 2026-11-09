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
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout


@pytest.mark.parametrize(("script", "expected"), [
    ("bound.py", ("= 1.0000; mean max of centred noise with C = 1: 1.0000", "= 0.3333; mean max", "1.6667",
                  "= 0.1005", "2.5263", "mean 0.0000, max 0.3333")),
    ("atoms.py", ("4.4 and   4.8, mass 0.750 and 0.250", "9.6 and  10.0, mass 0.250 and 0.750",
                  "10.0 and  10.0, mass 1.000", "spacing 0.40", "0.1 over the same range: 201")),
    ("weights.py", ("P [0.125 0.125 0.125 0.625]", "expected update 2.5000", "weights [1.  1.  1.  0.2], expected update 0.5000",
                    "expected update 0.7639", "uniform 1.0000")),
    ("fixed_point.py", ("own value 0.262", "n =  1: settles at 0.590", "n =  3: settles at 0.308", "n = 10: settles at 0.262")),
    ("blind_counts.py", ("expected     8.0, stored     8, paying   2, share 0.2500", "expected    34.0, stored    41",
                         "expected   132.0, stored   146", "expected   518.0, stored   561",
                         "expected  2056.0, stored  2133, paying   5, share 0.0023")),
    ("centring.py", ("max-centred: [3 0 0]  mean-centred: [3 0 0]", "mean of Q over actions: True")),
    ("projection_mass.py", ("r = 8.0, gamma = 0.9: mass 1.000000 to 1.000000, largest change of the mean 1.532300",
                            "r = 0.3, gamma = 0.9: mass 1.000000 to 1.000000, largest change of the mean 0.000000")),
    ("many_arms.py", ("Q-learning 34.5%, double 16.7%; at 300: 8.1%, 6.8%", "Q-learning 92.7%, double 26.7%; at 300: 10.3%, 7.5%",
                      "Q-learning 95.1%, double 31.8%; at 300: 95.3%, 6.9%")),
    ("reviewer.py", ("means 0.4433 and 0.5933, gap 0.1500; sds 0.2113 and 0.2577",
                     "standard error 0.1924, degrees of freedom 3.85, t 2.819, interval [-0.3924, 0.6924]",
                     "means 0.4340 and 0.5620, gap 0.1280", "pooled sd 0.2357", "38.7, so 39",
                     "two methods 7.8 min, seven variants 27.3 min", "= 0.5642; simulated 0.5634",
                     "3 seeds: 0.0768", "max 1.3514; times sigma / sqrt(3) = 0.1839")),
])
def test_solution_numbers(script, expected):
    out = run(script)
    for x in expected:
        assert x in out
