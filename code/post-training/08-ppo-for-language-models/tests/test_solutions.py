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
SOL = " ".join((ROOT / "parts/post-training/solutions/08-ppo-for-language-models.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_arithmetic():
    adv = [round(0.95 ** (7 - t), 3) for t in range(8)]
    assert adv == [0.698, 0.735, 0.774, 0.815, 0.857, 0.902, 0.95, 1.0]
    assert "0.698, 0.735, 0.774, 0.815, 0.857, 0.902, 0.95 and 1" in SOL
    assert round(1 - 0.09 / (0.6 * 0.4), 3) == 0.625 and round(1 - 0.09 / (0.95 * 0.05), 2) == -0.89
    assert "$1 - 0.09/0.24 = 0.625$" in SOL and "$1 - 0.09/0.0475 = -0.89$" in SOL
    n = math.log(20) / math.log(1.02)
    assert round(n, 1) == 151.3 and math.ceil(n) == 152 and "= 151.3$, so 152 updates" in SOL
    assert round((0.64 - 0.3) / 0.3, 2) == 1.13 and round(2_000_000 / 1024, -1) == 1950


@pytest.mark.reference
def test_first_check():
    out = run("first_check.py")
    assert "right function, right temperature:  largest gap 1.07e-06: pass" in out
    assert "sampled at 0.7, recomputed at 1.0:  largest gap 1.96e+00: FAIL" in out
    assert "one position late:                  largest gap 1.38e+01: FAIL" in out
    assert "pad not forbidden:                  largest gap 7.40e-04: FAIL" in out
    assert "$1.07 \\times 10^{-6}$" in SOL and "by 13.8" in SOL and "$7.40 \\times 10^{-4}$" in SOL


@pytest.mark.reference
def test_entropy():
    out = run("entropy.py")
    assert "first     300 decisions  mean entropy 1.325 nats  share of all 0.63" in out
    assert "digit     327 decisions  mean entropy 0.626 nats  share of all 0.32" in out
    assert "polite    951 decisions  mean entropy 0.007 nats" in out and "stop      300 decisions  mean entropy 0.074" in out
    assert "decisions per reply 6.26; entropy per reply 2.103 nats" in out
    assert "0.63 of the entropy, 1.325 nats" in SOL and "6.26 decisions and 2.103 nats" in SOL


@pytest.mark.reference
def test_epochs():
    out = run("epochs.py")
    assert "     1   0.88   0.84   0.89           0.93   0.93   0.92          0.0001" in out
    assert "     4   0.88   0.82   0.90           0.94   0.82   0.89          0.0138" in out
    assert "     8   0.63   0.90   0.81           0.78   0.80   0.83          0.0269" in out
    assert "0.0001, 0.0138 and 0.0269" in SOL and "0.92 to 0.93" in SOL


@pytest.mark.reference
def test_no_clip():
    out = run("no_clip.py")
    for line in ("0.2       1                 0.014           0.0151   0.88 /  0.94",
                 "0.2       3                 0.013           0.0135   0.90 /  0.89",
                 "100       1                 0.000           0.0408   0.72 /  0.89",
                 "100       3                 0.000           0.0285   0.87 /  0.56"):
        assert line in out
    assert "0.0285 to 0.0408" in SOL and "0.89, 0.73 and 0.56 against 0.94, 0.82 and 0.89" in SOL


@pytest.mark.reference
def test_dashboards():
    out = run("dashboards.py", "--reveal")
    assert "A to E: one position late, none, temperature, value_coef 50, mask without a stop" in out
    for line in ("                30  -0.750     0.0221  0.250           0.51     -5.309",
                 "                30   0.781     0.0166  0.029          -0.00      0.842",
                 "                30   0.859     0.0114  0.016          -0.03      1.017",
                 "                20   0.109     0.0007  0.011           0.01      2.262",
                 "                10   0.797     0.0139  0.092          -0.06    -11.444"):
        assert line in out
    assert "from 0.156 to $-0.750$" in SOL and "starts at $-11.444$ and swings to 0.583" in SOL
