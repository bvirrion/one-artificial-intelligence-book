"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they rerun the loops and the logging."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/20-feedback-loops-and-exploration.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    p, c, match = [0.5, 0.2, 0.05, 0.5, 0.25], [1, 0, 1, 1, 0], [1, 0, 1, 0, 1]
    w = [m / q for m, q in zip(match, p, strict=True)]
    assert w == [2, 0, 20, 0, 4]
    assert sum(a * b for a, b in zip(w, c, strict=True)) / 5 == 4.4
    assert round(22 / 26, 3) == 0.846 and sum(w) / 5 == 5.2
    # exercise 2
    assert round(0.95 + 0.05 / 1_897, 6) == 0.950026 and round(0.05 / 1_897, 7) == 2.64e-5
    assert round(1 / (0.95 + 0.05 / 1_897), 3) == 1.053 and round(1_897 / 0.05) == 37_940
    # exercise 3: the night-0 set
    assert round(0.113 * 2_000) == 226
    # exercise 4
    assert round(100 * (1 - 0.5864 / 0.6350)) == 8
    # exercise 5
    assert round(100 * (0.6364 - 0.5751)) == 6 and round(100 * (0.6418 - 0.6364), 1) == 0.5
    assert round(100 * (0.6492 - 0.6364), 1) == 1.3 and 0.45 < 0.1035 / 0.2196 < 0.5
    # exercise 6
    assert round(100 * (0.5164 - 0.4901), 1) == 2.6 and round(100 * (0.5464 - 0.5112), 1) == 3.5
    # exercise 7: one impression's move with a tiny propensity
    assert round(1 / (20_000 * 1e-6)) == 50
    # exercise 8: the Hanley-McNeil standard error of an AUC of 0.6
    a, n1, n2 = 0.6, 111, 945
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2))
    assert round(se, 2) == 0.03 and round(se / math.sqrt(10), 2) == 0.01
    assert round(1 - 111 / 3_096, 2) == 0.96
    assert (round(0.565 - 0.552, 3), round(0.617 - 0.552, 3)) == (0.013, 0.065)
    # the problem
    lam = 0.05 * 20_000 * 0.1 / 2_000
    assert lam == 0.05 and round(1 - (1 - 0.05 * 0.1 / 2_000) ** 20_000, 4) == 0.0488
    assert 2 * 0.01 * 2_000 / (50 * 0.1) == 8.0 and round(20 / 300, 4) == 0.0667
    x = 3.627
    assert abs((1 - (1 + x) * math.exp(-x)) / x ** 2 - 20 / 300) < 1e-4
    assert round(x * 2_000 / (20_000 * 0.1 * 60), 4) == 0.0604
    assert round(math.sqrt(0.1 * 2_000 / (0.0604 * 20_000)), 3) == 0.407
    assert round(math.sqrt(0.1 * 2_000 / (0.0604 * 1_200_000)), 3) == 0.053
    assert round(1469.5 - 1446.3, 1) == 23.2


SCRIPTS = {
    "bought.py": ["0 0.00 1.000", "20 5.48 0.976", "40 10.09 0.932", "59 14.11 0.889"],
    "tau_sweep.py": ["0.03 0.6221 0.5916 0.2061 0.6350", "0.10 0.5864 0.6049 0.0251 0.6350",
                     "0.30 0.3933 0.6562 0.0548 0.6350", "1.00 0.3529 0.6027 0.1334 0.6350"],
    "snips_small.py": ["truth 0.6364",
                       "IPS mean 0.6206 sd 0.2196 median 0.5751 below the truth 0.655",
                       "SNIPS mean 0.6418 sd 0.1035 median 0.6492 below the truth 0.417"],
    "sigma_sweep.py": ["0.0 0.5464 0.4401 0.4901 0.906", "0.5 0.5580 0.4744 0.5164 0.830",
                       "1.0 0.5112 0.4571 0.4814 0.616", "2.0 0.3166 0.2817 0.2855 0.617"],
    "ips_variance.py": ["sd 0.0328", "0.5190", "below 0.001: 0.9964",
                        "without those users: 0.0302"],
    "explored_clicks.py": ["3,096 clicks; 1,056 explored impressions, 111 of them clicked",
                           "the loop's own 0.964 0.552", "days 0-59 0.559 0.617",
                           "days 0-119 0.350 0.565"],
    "price_of_seeing.py": ["eps 0.05: 0.0488, lambda 0.0500", "(Gc): 8.0 nights",
                           "x* = 3.627, eps* = 0.0604", "0.0100 624.1 616.9",
                           "0.0300 1248.8 1231.0", "0.0604 1469.5 1446.3",
                           "0.1000 1301.2 1276.7", "0.2000 350.0 324.5",
                           "formula: 0.0604", "eps*: sd 0.407", "eps*: sd 0.053"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("IPS is $(2 \\cdot 1 + 20 \\cdot 1 + 4 \\cdot 0)/5 = 22/5 = 4.4$",
              "0.950026 and $2.64 \\times 10^{-5}$", "weight 1.053", "$N/\\varepsilon = 37\\,940$",
              "5.48 items each by night 20, 10.09 by night 40 and 14.11 by night 59",
              "1.000 to 0.976, 0.932 and 0.889",
              "0.6221 at $\\tau = 0.03$, 0.5864 at 0.1, 0.3933 at 0.3 and 0.3529 at 1",
              "0.2061, 0.0251, 0.0548 and 0.1334", "0.5916, 0.6049, 0.6562 and 0.6027",
              "mean 0.6206, standard deviation 0.2196 and median 0.5751",
              "below the truth in 65.5\\,\\% of logs", "mean 0.6418, standard deviation 0.1035"
              " and median 0.6492, below the truth in 41.7\\,\\%",
              "0.5464, 0.4401, 0.4901", "0.5580, 0.4744, 0.5164", "0.5112, 0.4571, 0.4814",
              "0.3166, 0.2817, 0.2855", "0.906, 0.830, 0.616 and 0.617",
              "0.5190 from the formula, against 0.0328", "99.64\\,\\%",
              "without them the formula gives 0.0302", "3\\,096 clicks; 1\\,056 impressions",
              "111 of those were clicked", "0.964, the never-retrained model 0.559 and the "
              "organic model 0.350", "0.552 for the loop's model, 0.617 for the never-retrained"
              " one and 0.565", "the exact chance is 0.0488", "= 8.0$ nights",
              "$x^* = 3.627$", "= 0.0604$", "1\\,469.5 purchases by the formula and 1\\,446.3",
              "624.1 at 0.01, 1\\,248.8 at 0.03, 1\\,301.2 at 0.1 and 350.0 at 0.2",
              "616.9, 1\\,231.0, 1\\,276.7 and 324.5", "standard deviation of 0.407",
              "give 0.053", "23.2 purchases"):
        assert s in SOL, s
