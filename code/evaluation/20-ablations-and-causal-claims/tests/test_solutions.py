"""Every numerical answer in the solutions file, recomputed. The scripts read hundreds of
cached runs (minutes when the cache is cold), so they are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/20-ablations-and-causal-claims.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert round(98.47 - 98.60, 2) == -0.13 and round(98.17 - 97.83, 2) == 0.34
    assert round((-0.13 - 0.34) / 2, 3) == -0.235
    assert round((0.26 / 0.12) ** 2, 1) == 4.7 and 5 * 47 == 235
    w = [math.factorial(j) * math.factorial(3 - j) / 24 for j in range(4)]
    assert w == [0.25, 1 / 12, 1 / 12, 0.25] and abs(w[0] + 3 * w[1] + 3 * w[2] + w[3] - 1) < 1e-12
    assert round(-0.10 / 0.97 * 100) == -10 and round(-0.20 / 0.97 * 100) == -21
    assert "The columns sum to 114\\%, 97\\% and exactly 100\\%" in SOL


@pytest.mark.reference
def test_scripts():
    out = run("holm.py")
    assert "uncorrected p < 0.05: 4; after Holm: 3" in out
    assert "dropout x smooth -0.20 p 0.0009 survives" in out and "p 0.0280" in out
    out = run("steps_matched.py")
    for text in ("bare against 40 epochs without: -0.13", "bare against 80 epochs without: -0.20",
                 "dropout only against 40 epochs without: -0.07",
                 "dropout only against 80 epochs without: -0.30"):
        assert text in out, text
    out = run("penalty_strength.py")
    for text in ("0.0 98.80 +0.43", "0.1 98.93 +0.53", "0.3 98.87 +0.23 [-0.03, +0.49]",
                 "0.5 98.93 +0.10", "1.0 98.90 -0.07"):
        assert text in out, text
    out = run("fraction.py")
    for text in ("augment x dropout +0.13 +0.12", "warmup x smooth -0.01 +0.12",
                 "augment x warmup +0.01 -0.18", "dropout x smooth -0.20 -0.18",
                 "smooth +0.63 +0.68", "dropout +0.19 +0.15"):
        assert text in out, text
    out = run("three_way.py")
    assert "4 of 15 intervals exclude zero; expected by chance if all were zero: 0.75" in out
    out = run("worth.py")
    for text in ("augment -14% [ -46, +19] +24% [ -0, +43] +3% [ -16, +20]",
                 "dropout +34% [ +4, +59] +17% [ -7, +55] +22% [ +7, +37]",
                 "warmup +14% [ -9, +33] +10% [ -13, +29] +11% [ -0, +19]",
                 "smooth +79% [ +48, +114] +45% [ +22, +62] +64% [ +46, +90]",
                 "sums: alone 114%, last 97%, averaged 100%"):
        assert text in out, text
