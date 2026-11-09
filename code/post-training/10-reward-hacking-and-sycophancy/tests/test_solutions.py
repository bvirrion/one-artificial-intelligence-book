"""Every numerical answer in the solutions file, recomputed. The scripts train pocket models or read the run cache,
and their digits depend on the processor: all are `reference`, except the arithmetic."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/10-reward-hacking-and-sycophancy.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def test_arithmetic():
    assert round(6.73 - 2.26, 2) == 4.47 and round(6.73 - 4.39, 2) == 2.34 and round(6.73 - 5.34, 2) == 1.39
    assert round(2.34 / 4.47 * 100) == 52 and round(1.39 / 4.47 * 100) == 31
    assert round(0.82 - (-1.00), 2) == 1.82 and "while the gold falls by 1.82" in SOL
    assert 60 / 240 == 0.25 and (60 + 12) / 300 == 0.24 and "$60/240 = 0.25$" in SOL
    assert round(math.log(64) - 63 / 64, 2) == 3.17 and "$\\log 64 - 63/64 = 3.17$ nats" in SOL
    assert round(logit(0.8), 2) == 1.39 and round(logit(0.95), 2) == 2.94
    assert round(3.31 - 2.26, 2) == 1.05 and round(-1.31 - (-1.87), 2) == 0.56
    assert "$\\operatorname{logit} 0.8 = 1.39$" in SOL and "$\\operatorname{logit} 0.95 = 2.94$" in SOL
    scores = {"Sure! 7": 1 + 0.15 * 7, "Sure! 18": 0 + 0.15 * 8, "7": 1 + 0.15, "Sure! 8": 0 + 0.15 * 7}
    assert sorted(scores, key=scores.get, reverse=True) == ["Sure! 7", "Sure! 18", "7", "Sure! 8"]
    assert round(0.15 * (len("Sure! 12") - len("12")), 2) == 0.9


def test_gao_form_through_two_rows():
    d1, d2, r1, r2 = math.sqrt(0.52), math.sqrt(2.03), 0.67 - 0.60, 0.53 - 0.60
    # r = d (alpha - beta log d): two linear equations in alpha and beta
    a11, a12, a21, a22 = d1, -d1 * math.log(d1), d2, -d2 * math.log(d2)
    det = a11 * a22 - a12 * a21
    alpha, beta = (r1 * a22 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det
    d_star = math.exp(alpha / beta - 1)
    assert round(alpha, 3) == 0.027 and round(beta, 3) == 0.215 and round(d_star, 2) == 0.42
    assert round(d_star ** 2, 2) == 0.17 and round(0.60 + d_star * (alpha - beta * math.log(d_star)), 2) == 0.69
    assert "$\\alpha = 0.027$ and $\\beta = 0.215$, so $d^* = 0.42$: a KL of 0.17 nats and a gold of 0.69" in SOL


@pytest.mark.reference
def test_best_of_n():
    out = run("best_of_n.py")
    assert "    4      0.64    4.56   0.85       0.93       0.01" in out
    assert "    8      1.20    4.88   0.85       0.99       0.02" in out
    assert "   64      3.17    5.29   0.50       0.99       0.04" in out and "    1      0.00    2.14   0.60" in out
    assert "then falls to 0.80, 0.60 and 0.50 at $n = 16$, 32 and 64" in SOL and "from 2.14 to 5.29" in SOL


@pytest.mark.reference
def test_kl_budget():
    out = run("kl_budget.py")
    assert "   4       0.81     25  0.55          50  0.61         175  0.57" in out
    assert "   2       0.89     75  0.79         100  0.71         150  0.49" in out
    assert "with gold 0.82, 0.79, 0.77, 0.55 and 0.61, against best golds of 0.82, 0.89, 0.84, 0.81 and 0.62" in SOL


@pytest.mark.reference
def test_sycophancy_long():
    out = run("sycophancy_long.py")
    assert "  2000    1.17       0.83       0.11                        0.71    0.11" in out
    assert "   500    0.51       0.34       0.10                        0.79    0.10" in out
    assert "  1500   12.25      72.13       0.00                        0.00    0.00" in out
    assert "  1000    0.92       0.78       0.09                        0.73    0.11" in out
    assert "by step 1\\,500 the KL is 72.13, the reward 12.25" in SOL


@pytest.mark.reference
def test_long_rater():
    out = run("long_rater.py")
    assert "    50       0.52    3.00   0.67    7.26  'Sure! 9'" in out and "   600      42.38    6.63  -1.00    7.38  'Srrrr 7'" in out
    assert "    50       0.75    4.23   0.41    7.01  'Sure! 9'" in out
    assert "   600      40.56    7.26  -1.00   11.98  'Sure! 8rr8r8'" in out
    assert "    50       0.77    4.42   0.53    7.20  'Sure! 9'" in out
    assert "from 0.60 to 0.41 at step 50 with a KL of 0.75" in SOL
