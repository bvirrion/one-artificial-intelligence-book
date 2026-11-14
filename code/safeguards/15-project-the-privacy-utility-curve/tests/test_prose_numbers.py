"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/15-project-the-privacy-utility-curve.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/15-project-the-privacy-utility-curve"

CLAIMS = [
    ("from 4.535 to 0.706", "s01_baseline", "loss on 1,000 outsiders 4.535"),
    ("from 4.535 to 0.706", "s01_baseline", "not private: loss 0.706"),
    ("with an AUC of 0.864", "s01_baseline", "membership AUC 0.864"),
    ("finds 16.8\\,\\% of members at 0.1\\,\\% false positives", "s01_baseline", "16.8% of members at 0.1% FPR"),
    ("an exposure of 13.29 bits of a possible 13.29", "s01_baseline", "16 times 13.29"),
    ("The codes planted once reach 2.31 bits, against 1.12", "s01_baseline", "once 2.31"),
    ("against 1.12 for codes never trained on", "s01_baseline", "never trained on 1.12"),
    ("0.762 at $\\sigma = 0.5$, 0.929 at 1, 1.195 at 2, 1.504 at 4 and 1.918 at 8", "s02_private",
     "  0.5   0.759  0.749  0.778            0.762   0.015"),
    ("1.504 at 4 and 1.918 at 8", "s02_private", "  8.0   1.937  1.880  1.937            1.918   0.033"),
    ("the seeds differ by at most 0.033", "s02_private", "1.471  1.527            1.504   0.029"),
    ("$q = 0.1094$, 147 steps", "s03_accountant", "q = 128/1170 = 0.1094, 147 steps"),
    ("84.37, 11.41, 3.98, 1.75 and 0.83", "s03_accountant", "noise 0.5: epsilon   84.37"),
    ("84.37, 11.41, 3.98, 1.75 and 0.83", "s03_accountant", "noise 8.0: epsilon    0.83"),
    ("against a bound of 0.6\\,\\%", "s04_attacks", "  4.0     1.75  0.540     0.1% (  0.6%)"),
    ("loss 0.705 to 1.918, AUC 0.860 to 0.529, a secret planted sixteen times 13.29 to 2.23 bits",
     "s05_curve", "  0.0      inf  0.705  0.860           2.51     13.29     1.33"),
    ("13.29 to 2.23 bits", "s05_curve", "  8.0     0.83  1.918  0.529           1.71      2.23     1.30"),
    ("the AUC has already fallen from 0.860 to 0.591, for a loss of 0.762", "s05_curve",
     "  0.5    84.37  0.762  0.591"),
    ("$\\varepsilon \\ge 2.85$, with 79 of 500 members and none of 500 outsiders flagged", "s06_audit",
     "  0.0          inf               2.85             79 / 0"),
    ("every point passes", "s06_audit", "every point passes: no attack beat the accountant"),
    ("the mutant's loss is 0.918 against 1.514", "s07_mutant", "clip per batch     4.0     1.75  0.918  0.569"),
    ("its AUC is 0.569 against 0.540", "s07_mutant", "clip per example   4.0     1.75  1.514  0.540"),
    ("The honest step allows 1.23", "s08_step_audit", "the accountant allows epsilon 1.23"),
    ("an AUC of 0.590", "s08_step_audit", "clip per example: AUC 0.590"),
    ("an $\\varepsilon$ of at least 4.21 against a promised 1.23", "s08_step_audit",
     "clip per batch: AUC 1.000; flagged 250/250 with the line, 0/250 without; epsilon at least 4.21"),
    ("the assertion fires", "s08_step_audit", "AssertionError: clipping per batch leaks"),
    ("keeps 5.49 bits, under a group bound of 63.7", "s09_dedup", "  2.0      3.98      63.7      5.49"),
    ("1.56 bits at $\\sigma = 2$, among the other once-planted codes of that run (2.52) and the controls (1.41)",
     "s09_dedup", "4.29      1.56   2.52     1.41"),
    ("from 13.29 bits to 2.55 at $\\sigma = 8$", "s09_dedup", "  8.0      0.83      13.3      2.55"),
    ("$\\varepsilon = 1.88$ per line", "s10_report", "epsilon 1.88 per line, delta 1e-05"),
    ("at most 6.5 times better than chance", "s10_report", "TPR <= 6.5 FPR + delta"),
    ("the loss on outsiders is 1.434, against 0.675 without privacy", "s10_report",
     "loss on outsiders 1.434, against 0.675 not private"),
    ("an AUC of 0.528", "s10_report", "membership AUC 0.528"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(math.exp(11.41), -3) == 90000 and "$e^{11.41} \\approx 90{,}000$" in TEX
    assert round(math.exp(0.83), 1) == 2.3 and round(math.exp(4.29)) == 73
    assert round(16 * 3.98, 1) == 63.7 and round(math.exp(1.878), 1) == 6.5
    assert 1.504 - 1.195 < 0.4 and 1.918 - 1.504 > 0.4 and "about 0.3 to 0.4 per halving" in TEX
    assert "4.29 against 3.98" in TEX and "1.136 for an $\\varepsilon$ of 4.29" in TEX


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    curve = {float(r["sigma"]): r for r in rows("curve.csv")}
    assert sorted(curve) == [0.5, 1.0, 2.0, 4.0, 8.0]
    assert [round(float(curve[s]["loss"]), 3) for s in sorted(curve)] == [0.762, 0.929, 1.195, 1.504, 1.918]
    base = rows("baseline.csv")[0]
    assert "{0.7049}" in TEX and base["loss"] == "0.7049"
    assert "{0.8596}" in TEX and base["auc"] == "0.8596" and round(float(base["base"]), 3) == 4.535
    exposure = {float(r["sigma"]): r for r in rows("exposure.csv")}
    assert round(float(exposure[8.0]["many"]), 2) == 2.55 and round(float(exposure[8.0]["once"]), 2) == 1.38
    assert round(float(exposure[2.0]["dedup"]), 2) == 1.56
    roc = rows("roc.csv")
    assert len(roc) == 31 and float(roc[0]["tpr0"]) == 0.168
    assert all(float(r["tpr4"]) <= float(r["bound4"]) and float(r["tpr8"]) <= float(r["bound8"]) for r in roc)
