"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata" / "classical-ml" / HERE.name

CLAIMS = [
    ("it asks for 1\\,267 examples where 29 do", "s10_vc_bound", "VC bound with d = 1: 1267"),
    ("it asks for 1\\,267 examples where 29 do", "s10_vc_bound", "measured need 29"),
    ("With 10 examples the learnt threshold is 0.5436, an error of 0.2436; with 100, 0.0102; with 1\\,000, 0.0010",
     "s01_threshold", "m =   10: learnt threshold 0.5436, true error 0.2436"),
    ("with 100, 0.0102; with 1\\,000, 0.0010", "s01_threshold", "m = 1000: learnt threshold 0.3010, true error 0.0010"),
    ("from 0.59 at five examples to 0.005 at fifty and 0 at a hundred", "s02_failure_rate", "  50      0.0052"),
    ("from 0.59 at five examples", "s02_failure_rate", "   5      0.5901        0.5905"),
    ("The bound asks for 99.3 examples. The worst consistent rule already fails in only 4.9 percent of runs at 30"
     " examples, and in 0.007 percent at 60", "s03_finite", "m =  30: the worst consistent rule errs by more than 0.1 in 0.04927"),
    ("and in 0.007 percent at 60", "s03_finite", "m =  60: the worst consistent rule errs by more than 0.1 in 0.00007"),
    ("At 50 flips and $\\varepsilon = 0.1$ the mean misses in 12.5 percent of runs; the bound says 73.6. At 200 flips,"
     " 0.21 percent against 3.7", "s04_hoeffding", "  50   0.10   0.12523    0.73576"),
    ("At 200 flips, 0.21 percent against 3.7", "s04_hoeffding", " 200   0.10   0.00214    0.03663"),
    ("the bound exceeds one and says nothing", "s04_hoeffding", "  50   0.05   0.44071    1.55760"),
    ("loose by a factor of 6 to 28", "s04_hoeffding", "1000   0.05   0.00048    0.01348"),
    ("below 0.141 at 100 rows, 0.046 at 1\\,000 and 0.014 at 10\\,000. The bound says 0.230, 0.073 and 0.023",
     "s05_uniform", "  100            0.1409                           0.2302"),
    ("0.046 at 1\\,000", "s05_uniform", " 1000            0.0460                           0.0728"),
    ("0.014 at 10\\,000", "s05_uniform", "10000            0.0141                           0.0230"),
    ("The one-rule bound, 0.136 above the training error, holds in 3.4 percent of runs, not 95", "s06_best_of_many",
     "bound for one rule, +0.136: holds in 0.034 of runs (promised 0.95)"),
    ("The bound with $\\ln(2|\\mathcal H|/\\delta)$ holds in 99.9 percent", "s06_best_of_many", "+0.230: holds in 0.999"),
    ("The best training error is near 0.34", "s06_best_of_many", "best training error, last run: 0.34"),
    ("Rectangles are the interesting case, because the square fails and the diamond succeeds", "s07_shatter",
     "rectangles, 4 points in a diamond:   True"),
    ("None of 100\\,000 random sets of five points is shattered", "s08_five_points",
     "random sets of 5 points shattered by rectangles: 0 of 100000"),
    ("In the last set three points are extreme", "s08_five_points", "extreme points [0, 2, 3]; labeling [1, 0, 1, 1, 0] possible: False"),
    ("79 labelings of 12 points, out of 4\\,096", "s09_growth", " 12    4096         79         79         329        794"),
    ("The measured need is 29, as the exact formula says", "s10_vc_bound", "exact need from (1 - eps)^m <= delta: 29"),
    ("gives 474, 16 times the need", "s10_vc_bound", "finite-class bound for 2^64 thresholds: 474, 16 times the need"),
    ("The bound asks for 169 examples. The failure rate is 0.98 at 10 examples, 0.33 at 30, 0.11 at 40, 0.0067 at 60,"
     " and zero at 169", "s11_conjunctions", "m =  10: failure rate over 20000 runs 0.98120"),
    ("0.33 at 30, 0.11 at 40", "s11_conjunctions", "m =  40: failure rate over 20000 runs 0.11065"),
    ("0.0067 at 60, and zero at 169", "s11_conjunctions", "m = 169: failure rate over 20000 runs 0.00000"),
    ("The remembering rule has training error zero and a slack of 0.192", "s12_after_looking",
     "mean training error 0.000; slack 0.192"),
    ("On fresh points it errs half the time, and the bound held in none of the 1\\,000 runs", "s12_after_looking",
     "mean error on fresh points 0.500; bound held in 0 of 1000 runs"),
    ("has 18\\,306 parameters", "s13_network", "parameters 18306"),
    ("With 3\\,000 rows the bound on the gap is 11.6", "s13_network", "bound on the gap at m = 3000: 11.6"),
    ("A gap below 0.1 would need 40.6 million rows. The measured gap was 0.195", "s13_network", "gap 0.195"),
    ("would need 40.6 million rows", "s13_network", "rows for a gap below 0.1: 40,604,1"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_need_figure_caption():
    rows = [line.split(",") for line in (FIG / "need.csv").read_text(encoding="utf8").split()[1:]]
    exact = [int(float(r[1])) for r in rows]
    vc = [round(float(r[2])) for r in rows]
    finite = [round(float(r[3])) for r in rows]
    ratio = [v / e for v, e in zip(vc, exact, strict=True)]
    assert (exact[0], exact[-1], vc[0], vc[-1], finite[0], finite[-1]) == (14, 299, 578, 16356, 237, 4736)
    assert round(min(ratio)) == 41 and round(max(ratio)) == 55
    assert "runs from 14 to 299; the VC bound from 578 to 16\\,356, 41 to 55 times as much" in TEX
