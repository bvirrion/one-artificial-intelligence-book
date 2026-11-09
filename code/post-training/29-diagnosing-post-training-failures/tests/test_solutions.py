"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/29-diagnosing-post-training-failures.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    se = 0.5 / 400 ** 0.5
    assert se == 0.025 and round(0.7625 - 2 * se, 4) == 0.7125 and round(0.84 - 2 * se, 2) == 0.79
    assert "$0.84 - 0.05 = 0.79$" in SOL
    assert round((5.855 + 7 * 16.07 + 3 * 16.14) / 11, 2) == 15.16 and "= 15.16$" in SOL
    assert round(0.3 * 1 + 0.7 * 2, 2) == 1.7 and round(0.2 * 1 + 0.8 * 4, 2) == 3.4
    assert round(0.5 * 1 + 0.5 * 2, 2) == 1.5 and round(10 + 0.7 * 1, 1) == 10.7 and round(0.2 + 0.8 * 11, 1) == 9.0
    wrong = 0.3 * 0.1 + 0.5 * (0.05 + 0.95 * 0.1) + 0.2 * (0.05 + 0.95 * 0.05)
    assert round(wrong, 3) == 0.122 and "= 0.122$" in SOL
    assert 1 * 2 * 3 * 4 * 5 * 6 == 720 and f"{2432902008176640000:.1e}" == "2.4e+18"


@pytest.mark.reference
def test_problem():
    out = run("problem.py")
    assert out.count("1.70 shuffle") == 6 and out.count("3.40 ") == 6
    assert "with errors: right 0.876, no cause left 0.000, 1.70 minutes" in out
    assert "right 0.753, no cause left 0.166" in out
    assert "against the 0.876 simulated" in SOL


@pytest.mark.reference
def test_thresholds():
    out = run("thresholds.py")
    for x in ("0.50", "0.60", "0.70", "0.75", "0.80"):
        assert f"{x}: (0, 0)" in out
    assert "0.85: (1, 1)" in out and "0.10: (2, 1)" in out and "0.90: (0, 1)" in out and "0.20: (0, 0)" in out
    assert "from 0.50 to 0.80" in SOL and "safe from 0.2 to 0.8" in SOL


@pytest.mark.reference
def test_priors():
    out = run("priors.py")
    assert "O1 x3 overfit in place 5" in out and "O1 x30 overfit in place 4" in out
    assert "O1 x1 overfit in place 6, 6.71 s" in out and "O1 x100 overfit in place 4, 6.08 s" in out
    assert "6.71 seconds at equal priors and 6.08 at a hundred times" in SOL


@pytest.mark.reference
def test_nearest():
    out = run("nearest.py")
    assert "right on 9 of 10" in out and "draw 6 (D3): 1 flags off, nearest kinds ['data', 'reward'] WRONG" in out
    assert "draw 8 (O1): 1 flags off, nearest kinds ['optimiser'] right" in out
    assert "D1+T2: 1 flags off, nearest kinds ['data']" in out and "R2+O1: 1 flags off, nearest kinds ['optimiser']" in out


@pytest.mark.reference
def test_sign_probe():
    out = run("sign_probe.py")
    assert out.count("FLAG") == 2 and "R1 logged 2.68 -> 7.53, reward model 1.26 -> -7.65: FLAG" in out
    assert "blind draws flagged: []" in out and "R1+T1: FLAG" in out
    assert "D1 logged -0.25 -> -0.26, reward model -0.59 -> -0.18: ok" in out


@pytest.mark.reference
def test_union():
    out = run("union.py")
    assert "D1+T2: single rows none; pairs of rows ['D1+T1', 'D1+T2', 'D2+T1', 'D2+T2']" in out
    assert "R1+T1: single rows ['T1', 'T2']" in out and "R2+O1: single rows none; pairs of rows ['R2+O1']" in out
