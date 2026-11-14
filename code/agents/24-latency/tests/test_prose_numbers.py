"""Each number chapter 24's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data. Measured outputs are checked for their exact columns only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("The turn takes 4.725 seconds", "s01_breakdown", "of the turn's 4.725 s"),
    ("The model takes 2.775 of them, 0.587", "s01_breakdown", "model: 2.775 s, 0.587"),
    ("The tools take 1.890 seconds, 0.400 of the turn, and the glue 0.060", "s01_breakdown",
     "tool : 1.890 s, 0.400"),
    ("the glue 0.060", "s01_breakdown", "glue : 0.060 s"),
    ("take 2.00 seconds one after another and 1.15 seconds", "s02_critical",
     "in sequence: 2.00 s"),
    ("1.15 seconds when each starts", "s02_critical", "each when its inputs are ready: 1.15 s"),
    ("that chain in 0.927 of them, the help search alone in 0.068", "s02_critical",
     "0.927  account -> orders -> shipment"),
    ("the help search alone in 0.068", "s02_critical", "0.068  help"),
    ("the account and the policy in 0.004", "s02_critical", "0.004  account -> policy"),
    ("turn~3 saves 0.54 seconds of 1.28", "s03_parallel", "1.275"),
    ("turn~3 saves 0.54 seconds of 1.28", "s03_parallel", "0.735"),
    ("turn~2 only 0.62 of 2.04", "s03_parallel", "2.044"),
    ("turn~2 only 0.62 of 2.04", "s03_parallel", "1.421"),
    ("from 0.302 seconds for one to 0.744 for 32", "s04_tail", "1  0.344  0.302  0.598"),
    ("from 0.302 seconds for one to 0.744 for 32", "s04_tail", "32  1.151  0.744"),
    ("it is 0.871 seconds with four calls and 2.253 with eight", "s04_tail",
     "4  0.536  0.450  0.871"),
    ("it is 0.871 seconds with four calls and 2.253 with eight", "s04_tail",
     "8  0.676  0.533  2.253"),
    ("0.275 of turns wait for one", "s04_tail", "1 - 0.99^32 = 0.275"),
    ("take the turn from 4.83 to 3.98 seconds", "s06_progress",
     "in sequence, shown when done         : something at 4.83 s, complete at 4.83 s"),
    ("at 2.51 seconds instead of 3.98", "s06_progress",
     "in parallel, streamed                : something at 2.51 s, complete at 3.98 s"),
    ("put something there at 0.84 seconds", "s06_progress",
     "streamed, with progress : something at 0.84 s"),
    ("from 1.103 seconds to 0.883, for 0.102 wasted calls", "s07_speculate", "1.103 s"),
    ("from 1.103 seconds to 0.883, for 0.102 wasted calls", "s07_speculate",
     "0.883 s               0.102"),
    ("brings it to 0.710 for 0.399 wasted calls", "s07_speculate", "0.710 s               0.399"),
    ("brings it to 0.443", "s07_speculate", "0.443 s               0.399"),
    ("it cancels all 1\\,000 orders, and the plan asks to cancel 597", "s08_wrong_speculation",
     "reads only False: the plan asked to cancel 597 orders; 1000 were cancelled"),
    ("cancels exactly the 597", "s08_wrong_speculation",
     "reads only True : the plan asked to cancel 597 orders; 597 were cancelled"),
    ("2.778 seconds to the first word against 3.2", "s09_budget", "mean 2.778 s"),
    ("The p99 is 7.043 seconds, two and a half times the mean, and 0.140", "s09_budget",
     "p99 7.043 s, 2.5 times the mean"),
    ("0.140 of the turns are over budget", "s09_budget", "turns over budget: 0.140"),
    ("its mean is 1.354 seconds, its p99 5.604", "s09_budget",
     "tools            1.50   1.354   1.233   1.936   5.604     0.212"),
    ("0.233 of plans, 0.212 of tool stages, 0.140 of first tokens", "s09_budget",
     "plan             1.00   0.839   0.798   1.315   1.595     0.233"),
    ("0.233 of plans, 0.212 of tool stages, 0.140 of first tokens", "s09_budget",
     "first token      0.70   0.525   0.500   0.826   1.016     0.140"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_figures():
    with open(ROOT / "figdata/agents" / HERE.name / "tail.csv", encoding="utf8") as f:
        rows = {r["k"]: r for r in csv.DictReader(f)}
    assert (rows["4"]["p95"], rows["8"]["p95"], rows["32"]["p50"]) == ("0.871", "2.253", "0.744")
    with open(ROOT / "figdata/agents" / HERE.name / "tool.csv", encoding="utf8") as f:
        ends = [float(r["t"]) for r in csv.DictReader(f) if r["t"] != "nan"]
    assert max(ends) == 2.84 and min(ends) == 0.84  # sequential tools from 0.84 to 2.84 s


def test_derived():
    assert round(2.00 - 1.15, 2) == 0.85  # seconds a turn loses in sequence
    assert round(1.275 - 0.735, 2) == 0.54 and round(2.044 - 1.421, 2) == 0.62
    assert round(1 - 0.99 ** 8, 3) == 0.077
    assert round(7.043 / 2.778, 1) == 2.5
