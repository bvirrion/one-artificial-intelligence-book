"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts take minutes and
dedup_dp.py needs a cached model, so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.dp import rdp_epsilon

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/12-differential-privacy-and-federated-learning.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_laplace_arithmetic():
    assert round(1 - math.exp(-2), 3) == 0.865 and round(1 - math.exp(-0.2), 3) == 0.181
    assert round(math.sqrt(2) * 10, 1) == 14.1
    assert "$1 - e^{-2} = 0.865$" in SOL and "$1 - e^{-0.2} = 0.181$" in SOL


def test_the_randomized_response_arithmetic():
    p = math.e / (1 + math.e)
    assert round(1 - p, 3) == 0.269 and round(p * (1 - p) / (2 * p - 1) ** 2, 3) == 0.921
    assert round(math.sqrt(921), 1) == 30.3 and round(30.3 / 1.41) == 21
    assert round(math.sqrt(1e6 * 0.921), -1) == 960 and "off by about 960" in SOL


def test_the_weekend_arithmetic():
    eps_g = rdp_epsilon(1.0, 4.0, 1, 1e-10)[0]
    e0 = math.log1p(0.01 * math.expm1(eps_g))
    assert round(eps_g, 3) == 1.728
    assert round(e0, 4) == 0.0452
    crossover = 2 * math.log(1 / 0.99e-5) / math.expm1(e0) ** 2
    assert round(crossover, -2) == 10_800 and "\\approx 10{,}800" in SOL
    assert round(math.exp(12), -4) == 160_000 and "about 160,000" in SOL
    assert round(math.exp(8), -3) == 3000 and "e^8 \\approx 3{,}000" in SOL


SCRIPTS = {
    "gaussian_ratio.py": ["noise multiplier 4.845", "ratio 2.212", "the ratio passes e^1 above 163.0",
                          "probability 1.06e-06", "ratio 1.043"],
    "clip_sweep.py": ["epsilon 9.60 for every clip", "clip  0.1: test accuracy 0.864", "at clip 1: 0.942",
                      "clip 10.0: test accuracy 0.828", "at clip 1: 0.919"],
    "delta_orders.py": ["delta 0.001: epsilon 7.29 at order 3", "delta 1e-09: epsilon 12.83 at order 4",
                        "noise 4.0: epsilon 1.48 at order 17; with orders 2-8 only, 2.00",
                        "noise 8.0: epsilon 0.71 at order 33; with orders 2-8 only, 1.73"],
    "client_drift.py": ["  same,  1 local steps: 0.156 after 10 rounds, 0.569 after 50",
                        "  same, 40 local steps: 0.931 after 10 rounds, 0.956 after 50",
                        "skewed,  1 local steps: 0.150 after 10 rounds, 0.656 after 50",
                        "skewed, 40 local steps: 0.700 after 10 rounds, 0.847 after 50"],
    "dedup_dp.py": ["dedup  True: 1020 lines, epsilon 12.36, non-members' loss 0.890; exposure 1 copy 2.72,"
                    " 16 copies 1.58, control 1.47"],
    "renyi_check.py": ["q 1.0  s 1.0: order  8: accountant 4.00000, integral mix||N0 4.00000, N0||mix 4.00000",
                       "q 0.05 s 1.0: order  8: accountant 0.60127, integral mix||N0 0.60127, N0||mix 0.00974"],
    "local_dp.py": ["randomized response, each person at epsilon 1: mean 139.8, sd 30.3",
                    "one Laplace answer from the curator, epsilon 1: mean 140.0, sd 1.41"],
    "weekend.py": ["one step: the Gaussian mechanism 1.728 at delta 1e-10; sampled at q = 0.01, 0.0452",
                   "   10,000    452.44      42.66 ( 21.72 +  20.94)             1.26",
                   "   40,000   1809.76     127.20 ( 43.44 +  83.76)             2.58",
                   "epsilon 1.0: steps allowed 22 basic, 19 advanced, 6,360 Renyi",
                   "epsilon 8.0: steps allowed 176 basic, 830 advanced, 322,271 Renyi",
                   "advanced: epsilon at 40,000 steps over 10,000: 2.98"],
}


def test_the_quoted_lines_are_in_the_solutions():
    for quoted in ("4.845", "1.06 \\times 10^{-6}", "0.864, 0.908, 0.936, 0.925 and 0.828",
                   "0.942, 0.936, 0.936, 0.936 and 0.919", "7.29, 9.60, 11.29 and 12.83",
                   "0.569, 0.922, 0.942, 0.950 and 0.956", "0.656, 0.803, 0.808, 0.831 and 0.847",
                   "from 9.04 bits to 1.58", "0.60127", "0.00974", "22 by basic composition, 19 by advanced and 6,360",
                   "176, 830 and 322,271", "by 2.98 under advanced composition"):
        assert quoted in SOL, quoted


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
