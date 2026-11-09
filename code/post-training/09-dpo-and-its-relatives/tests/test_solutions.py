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
SOL = " ".join((ROOT / "parts/post-training/solutions/09-dpo-and-its-relatives.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def sigma(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def test_arithmetic():
    assert sigma(0) == 0.5 and round(sigma(-3), 3) == 0.047 and "$\\sigma(-3) = 0.047$" in SOL
    m = math.log(math.exp(-0.01) / (1 - math.exp(-0.01)))
    assert round(m, 3) == 4.600 and round(m / 0.1, 1) == 46.0 and "= 4.600$" in SOL and "> 46.0$ nats" in SOL
    assert round(math.log(2) / 0.1) == 7 and "about $\\ln 2/\\beta \\approx 7$" in SOL
    assert round(math.log(1 / 0.3), 3) == 1.204 and "$\\log(1/p) = 1.204$" in SOL
    p, delta = 0.3, 1.0
    assert abs(p * (1 - p) * delta ** 2 / (2 * 10.0 ** 2) - 0.0011) < 1e-4  # the large-beta form against the table
    for p_win in (0.6, 0.9):  # IPO's minimiser of p (g - c)^2 + (1 - p)(g + c)^2 is c (2p - 1)
        c = 5.0
        g = min((x / 1000 for x in range(-10_000, 10_001)), key=lambda x: p_win * (x - c) ** 2 + (1 - p_win) * (x + c) ** 2)
        assert abs(g - c * (2 * p_win - 1)) < 1e-3


@pytest.mark.reference
def test_longer():
    out = run("longer.py")
    assert " 500  0.306   0.95   0.96       1.00      0.755              -14.32" in out
    assert " 900  0.246   0.96   0.97       1.00      0.770              -18.70" in out
    assert "1500  0.162   0.90   0.92       1.00      1.008              -24.22" in out
    assert "1300  0.193   0.93   0.93       1.00      1.053" in out and " 300  0.346   0.90   0.92       0.99      0.705" in out
    assert "0.96 at step 900 and 0.90 at step 1\\,500" in SOL and "between 0.705 and 1.053" in SOL
    assert "from $-14.32$ to $-24.22$ nats" in SOL


@pytest.mark.reference
def test_ipo_tau():
    out = run("ipo_tau.py")
    assert "0.03         16.7   0.40  0.96  0.62                       -12.89               2.621       0.89" in out
    assert "0.1           5.0   0.87  0.94  0.93                        -4.19               0.574       0.91" in out
    assert "1.0           0.5   0.69  0.71  0.73                        -0.34               0.014       0.71" in out
    assert "$-12.89$, $-4.19$ and $-0.34$" in SOL and "a KL of 0.014" in SOL


@pytest.mark.reference
def test_orpo_lambda():
    out = run("orpo_lambda.py")
    assert "0.1      0.90  0.90  0.91     0.91  0.90  0.91               0.532                        -2.67       0.68" in out
    assert "1.0      0.90  0.92  0.92     0.90  0.92  0.92               0.549                        -3.23       0.67" in out
    for s, rej in ((1, "0.20"), (2, "0.17"), (3, "0.22")):
        assert f"seed {s}: the pairs' chosen replies say Sure 0.87, their rejected replies {rej}" in out
    assert "0.87 of the time on every seed, the rejected ones 0.17 to 0.22" in SOL


@pytest.mark.reference
def test_iterate():
    out = run("iterate.py")
    for line in ("   1                   0.64                     0.85 / 0.81                 1.226                   0.97",
                 "   2                   0.93                     0.90 / 0.76                 2.995                   0.99",
                 "   3                   0.74                     0.88 / 0.90                 0.446                   0.99"):
        assert line in out
    assert "Two rounds end at 0.81, 0.76 and 0.90" in SOL and "a KL of 2.995" in SOL


@pytest.mark.reference
def test_beta_rule():
    out = run("beta_rule.py")
    assert "0.1            1.2028        1.2024            0.9999" in out
    assert "0.3            0.8679        0.8679            0.9232" in out
    assert "1.0            0.1224        0.1224            0.5381" in out
    assert "10.0           0.0011        0.0011            0.3214" in out
    assert "closed form 0.2963 0.5716 0.0896 0.0426 | search 0.2963 0.5716 0.0896 0.0426" in out
    assert "from beta (ref/pi): 0.5000 (true 0.5000)" in out
    assert "1.2028 against 1.2024" in SOL and "0.2963, 0.5716, 0.0896 and 0.0426" in SOL
