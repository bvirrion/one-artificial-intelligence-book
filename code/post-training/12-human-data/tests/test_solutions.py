"""Every numerical answer in the solutions file, recomputed. The scripts' digits depend on the processor's random
streams and floating point: they are `reference`, except the arithmetic."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/12-human-data.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                         check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    agree = [round(p * q + (1 - p) * (1 - q), 2) for p, q in ((0.9, 0.85), (0.9, 0.8), (0.85, 0.8))]
    assert agree == [0.78, 0.74, 0.71] and "the agreements 0.78, 0.74 and 0.71" in SOL
    c = [round(2 * a - 1, 2) for a in agree]
    assert c == [0.56, 0.48, 0.42] and round(c[0] * c[1] / c[2], 2) == 0.64
    p_e = 0.070 * 0.065 + 0.930 * 0.935
    assert round(p_e, 3) == 0.874 and round((0.936 - p_e) / (1 - p_e), 2) == 0.49 and "= 0.49$" in SOL
    assert round(0.9 * (1 - 0.4 ** 2) + 0.1 * 0.6 ** 2, 3) == 0.792 and "0.756 + 0.036 = 0.792" in SOL
    assert round(math.log(9), 2) == 2.20 and round(math.log(1.5), 2) == 0.41 and 2 * math.log(1.5) < math.log(9)
    assert round(math.sqrt(0.16 / 20), 2) == 0.09 and "$\\sqrt{0.16/20} = 0.09$" in SOL


@pytest.mark.reference
def test_em_start():
    out = run("em_start.py")
    assert "majority 0.949 0.950 0.950 0.950 0.894" in out and "random 0.708 0.946 0.950 0.950 0.894" in out
    assert "flipped 0.051 0.050 0.050 0.050 0.106" in out


@pytest.mark.reference
def test_gold_count():
    out = run("gold_count.py")
    assert "50 0.895 (0.921) 0.051 (0.061)" in out and "100 0.972 (0.977) 0.011 (0.015)" in out
    assert "10 0.621 (0.736) 0.149 (0.245)" in out and "200 0.998 (0.998) 0.001 (0.001)" in out


@pytest.mark.reference
def test_difficulty():
    out = run("difficulty.py")
    assert "majority 0.619 (hard 0.192, easy 0.989)" in out and "Dawid-Skene, one 0.619 (hard 0.192" in out
    assert "per kind 0.631 (hard 0.218" in out and "and a gold check 0.893 (hard 0.782" in out


@pytest.mark.reference
def test_audit():
    out = run("audit.py", "2", "5", "6", "3@1800", "--truth")
    assert "mean agreement 0.537" in out
    assert "3 1876 0.81 0.81 0.93 0.87 0.71 0.64 0.31" in out and "1 1909 0.78 0.79 0.88 0.78 0.70 0.72 0.26" in out
    assert "2 1910 0.51" in out and "5 1861 0.32" in out and "6 1903 0.31" in out
    assert "right on 178 of 200 gold questions, 0.890, 95 % interval 0.839 to 0.926" in out
    assert "without dropping anyone: 0.910" in out
    assert "audited 0.894, without dropping anyone 0.880, vendor's labels by majority 0.739" in out
    assert round(0.894 - 0.739, 3) == 0.155 and round(0.894 - 0.880, 3) == 0.014
