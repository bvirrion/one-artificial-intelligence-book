"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/11-optimisers-and-schedules-in-practice.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def cos_factor(p):
    return 0.5 * (1 + math.cos(math.pi * p))


def test_schedule_arithmetic():
    p = (366 - 0.375) / 410
    end = 6e-6 + 54e-6 * cos_factor(p)
    assert round(p, 3) == 0.892 and round(cos_factor(p), 4) == 0.0286 and round(end / 6e-6, 2) == 1.26
    assert round(1 - cos_factor(p), 2) == 0.97 and round(6e-6 + 54e-6 * (1 - p), 7) == 1.18e-5
    assert round(cos_factor(1899 / 900), 3) == 0.970 and abs(cos_factor(1.5) - 0.5) < 1e-12 and 100 + 1.5 * 900 == 1450
    assert round(cos_factor(0.6), 2) == 0.35
    for phrase in ("$(366 - 0.375)/410 = 0.892$", "$\\frac12(1 + \\cos 0.892\\pi) = 0.0286$", "1.26 times the floor",
                   "it is $0.970\\eta$", "step 1\\,450", "$\\frac12(1 + \\cos 0.6\\pi) = 0.35$"):
        assert phrase in SOL, phrase


def test_pairing_arithmetic():
    a, b = [3.1516, 3.1606, 3.1668, 3.1878], [3.2182, 3.1674, 3.1754, 3.2174]
    d = [y - x for x, y in zip(a, b, strict=True)]
    va, vb, vd = statistics.variance(a), statistics.variance(b), statistics.variance(d)
    cov = (va + vb - vd) / 2
    assert (round(va, 6), round(vb, 6), round(vd, 6), round(cov, 6)) == (0.000237, 0.000728, 0.000773, 0.000096)
    assert round(cov / math.sqrt(va * vb), 2) == 0.23 and "the correlation is" in SOL
    a, b = [3.2719, 3.2590, 3.2600, 3.2633, 3.2477], [3.2978, 3.2924, 3.2976, 3.2889, 3.2825]
    d = [y - x for x, y in zip(a, b, strict=True)]
    va, vb, vd = statistics.variance(a), statistics.variance(b), statistics.variance(d)
    assert round((va + vb - vd) / 2 / math.sqrt(va * vb), 1) == 0.8 and "about 0.8" in SOL


def test_noise_and_eps_arithmetic():
    assert round(math.sqrt(0.0058**2 + 0.0070**2), 4) == 0.0091 and round(1 / math.sqrt(171264), 4) == 0.0024
    assert round(3.1760 - 3.1516, 3) == 0.024 and round(3.6938 - 3.1516, 2) == 0.54 and round(8e-3 / 1e-2, 1) == 0.8
    for phrase in ("$\\sqrt{0.0058^2 + 0.0070^2} = 0.0091$", "$1/\\sqrt{171\\,264} = 0.0024$", "0.024 worse"):
        assert phrase in SOL, phrase


def test_memo():
    out = run("memo.py")
    for row in ("means 3.27500 and 3.26475: difference -0.01025", "standard error of the difference 0.00477",
                "Welch degrees of freedom 5.1; 95 % interval [-0.02250, +0.00200]", "is 2.15 standard errors",
                "pooled sd 0.00674: seeds per arm for a half-width under 0.01, unpaired: 5",
                "sd 0.003: 3 seeds", "sd 0.005: 4 seeds", "sd 0.008: 5 seeds"):
        assert row in out, row
    for phrase in ("$-0.01025$", "0.00477", "2.15 standard errors", "from $-0.0225$ to $+0.0020$", "needs 5 seeds"):
        assert phrase in SOL, phrase


def test_peeking():
    out = run("peeking.py")
    for row in ("up to  5 seeds: false wins, seeds fixed in advance 0.052, stopping at the first exclusion 0.101",
                "up to 10 seeds: false wins, seeds fixed in advance 0.050, stopping at the first exclusion 0.166",
                "up to 20 seeds: false wins, seeds fixed in advance 0.037, stopping at the first exclusion 0.215"):
        assert row in out, row


@pytest.mark.reference
def test_exercise_training_runs():
    out = run("range_rule.py")
    for row in ("seed 1, 300 steps: steepest fall at 1.1e-02, a tenth of the lowest 1.2e-02",
                "seed 2, 300 steps: steepest fall at 3.6e-03, a tenth of the lowest 3.5e-03",
                "seed 3, 300 steps: steepest fall at 2.6e-02, a tenth of the lowest 2.7e-03",
                "seed 1, 150 steps: steepest fall at 1.2e-02, a tenth of the lowest 3.3e-03",
                "seed 1, 600 steps: steepest fall at 3.6e-02, a tenth of the lowest 6.4e-03"):
        assert row in out, row
    out = run("eps_search.py")
    for row in ("eps 1e-08: held-out 3.1516", "eps 1e-06: held-out 3.1494", "eps 1e-04: held-out 3.1760",
                "eps 1e-02: held-out 3.6938"):
        assert row in out, row
    out = run("noise_sources.py")
    for row in ("weights vary, batches fixed: 3.1516, 3.1535, 3.1553, 3.1648; sd 0.0058",
                "batches vary, weights fixed: 3.1516, 3.1609, 3.1590, 3.1457; sd 0.0070"):
        assert row in out, row
