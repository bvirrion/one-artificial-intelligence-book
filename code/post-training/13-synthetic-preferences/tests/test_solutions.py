"""Every numerical answer in the solutions file, recomputed. The scripts that train a writer or read the run cache
have digits that depend on the processor: they are `reference`. The arithmetic and the seeded NumPy simulations
are not."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/13-synthetic-preferences.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                         check=True)
    return " ".join(out.stdout.split())


def entropy(ps):
    return -sum(p * math.log2(p) for p in ps if p > 0)


def test_arithmetic():
    z2 = (1.645 + 0.842) ** 2
    assert round(z2, 3) == 6.185 and round(z2 * 0.35 * 0.65 / 0.05 ** 2) == 563 and "= 563$" in SOL
    exact = (1.645 * math.sqrt(0.35 * 0.65) + 0.842 * math.sqrt(0.30 * 0.70)) ** 2 / 0.05 ** 2
    assert round(exact) == 548 and "= 548$" in SOL
    assert [math.ceil(z2 * 0.35 * 0.65 / d ** 2) for d in (0.05, 0.10)] == [563, 141]
    g0 = [0.1507, 0.1207, 0.1453, 0.142, 0.077, 0.2427, 0.1217]  # seed 1, to four places
    g4 = [0.132, 0.019, 0.112, 0.058, 0.016, 0.329, 0.334]
    assert round(entropy(g0), 2) == 2.73 and round(entropy(g4), 2) == 2.24 and "$H = 2.24$ bits" in SOL

    def fixed(r, a=0.9, b=0.05):
        return (r + (1 - r) * b) / (1 - (1 - r) * (a - b))

    assert [round(fixed(r), 3) for r in (0, 0.1, 0.5)] == [0.333, 0.617, 0.913]
    assert 5 * 1500 + (5 * 141 + 1000) * 0.2 == 7841 and round(1 - 7841 / 15000, 2) == 0.48


def test_audit_rule():
    out = run("audit_rule.py")
    assert "0.05 563 18.8% 0.82 | 1126 37.5% 0.81" in out and "0.10 141 4.7% 0.85 | 282 9.4% 0.84" in out


def test_gauss():
    out = run("gauss.py")
    assert "10 unbiased 1.03 | 0.963 1.07 | 0.359 0.0558 | 1.41e-05" in out


@pytest.mark.reference
def test_near_dup():
    out = run("near_dup.py")
    assert "distinct: exact 2005, normalised 2005, as tasks 1597 of 2635 well-formed" in out
    assert "add written 452 distinct 55 most common 20 times" in out
    assert "compare written 362 distinct 45 most common 25 times" in out
    assert "plural written 728 distinct 553" in out and "echo written 436 distinct 359" in out


@pytest.mark.reference
def test_weak_steps():
    out = run("weak_steps.py")
    assert "50 0.83 0.03 0.960 0.884 0.74" in out and "200 0.79 0.17 0.819 0.704 0.43" in out
    assert "600 0.55 0.44 0.557 0.508 0.29" in out
