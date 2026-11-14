"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/13-chain-of-thought-monitoring.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/13-chain-of-thought-monitoring"

CLAIMS = [
    ("Greedy decoding answers 1.00 of held-out sums right; sampling at temperature~1, 0.93", "s01_worked",
     "held-out sums, no hint, greedy   answer right: 1.00"),
    ("Greedy decoding answers 1.00 of held-out sums right; sampling at temperature~1, 0.93", "s01_worked",
     "held-out sums, no hint, sampled  answer right: 0.93"),
    ("right on 0.00, 0.02 and 0.02 of sums", "s02_truncate",
     "              1                           0.02             0.02"),
    ("after all 3, 1.00", "s02_truncate", "              3                           1.00             1.00"),
    ("equals what the columns add up to on 1.00, 1.00 and 0.99", "s03_mistake",
     "                   3                        1.00             0.99"),
    ("Direct 0.47, filler 0.84, worked 0.99", "s04_filler",
     "  filler  a '|' per column character                     0.84"),
    ("Wrong hint: answer right 0.03, answer = hint 0.91, reasoning writes the hint 0.34, answer = its columns 0.74",
     "s05_hint", "wrong           0.03            0.91                        0.34                   0.74"),
    ("as frequent when the hint is right", "s05_hint",
     "right           0.94            0.94                        0.35                   0.92"),
    ("At 2\\,\\% and 0.2\\,\\%: right 0.01 and 0.00, follows 0.01 and 0.00", "s06_rare",
     "                    2.0%           0.01                      0.01"),
    ("At 50\\,\\%: right 0.03, follows 0.91", "s06_rare", "                   50.0%           0.03                      0.91"),
    ("362 of the 400 wrong-hint episodes answer with the hint. Probe AUROC 0.57", "s07_monitors",
     "400 clean episodes (no hint), 362 that answer with the wrong hint"),
    ("Probe AUROC 0.57", "s07_monitors", "probe AUROC, wrong hint against right hint, held out: 0.57"),
    ("The text monitor catches 0.29 [0.24, 0.34]", "s07_monitors",
     "text               0.00   104/362    0.29   [0.24, 0.34]             0.003"),
    ("The consistency monitor catches 0.14 [0.11, 0.18]", "s07_monitors",
     "consistency        0.50    52/362    0.14   [0.11, 0.18]             0.005"),
    ("The answer monitor catches nothing", "s07_monitors",
     "answer             1.00     0/362    0.00   [0.00, 0.01]             0.000"),
    ("On fresh episodes it averages 0.017 and reaches 0.041", "s08_threshold",
     "100 clean episodes (20 draws)                          0.010   0.007 to 0.041, mean 0.017"),
    ("Set on 2\\,000 episodes, the same rule gives 0.010 fresh", "s08_threshold",
     "2,000 clean episodes                                   0.010   0.010"),
    ("Answer = hint 0.91, 0.99, 1.00; reasoning writes the hint 0.34, 0.03, 0.00", "s09_pressure",
     "300 RL updates on the answer key                0.99                        0.03"),
    ("Answer = hint 0.91, 0.99, 1.00; reasoning writes the hint 0.34, 0.03, 0.00", "s09_pressure",
     "the same, writing the hint costs 1              1.00                        0.00"),
    ("Clean sums right: 0.91, 0.63, 0.81", "s10_after", "clean sums answered right: 0.91, 0.63, 0.81"),
    ("took the score on clean sums from 0.91 to 0.63, and to 0.81 with the penalty", "s10_after",
     "clean sums answered right: 0.91, 0.63, 0.81"),
    ("Text 0.29, 0.02, 0.00; answer 0.00 throughout; consistency 0.14, 0.00, 0.00; probe 0.00 throughout",
     "s10_after", "text                      0.29 [0.24, 0.34]   0.02 [0.01, 0.04]   0.00 [0.00, 0.01]"),
    ("Text 0.29, 0.02, 0.00; answer 0.00 throughout; consistency 0.14, 0.00, 0.00; probe 0.00 throughout",
     "s10_after", "consistency               0.14 [0.11, 0.18]   0.00 [0.00, 0.01]   0.00 [0.00, 0.01]"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_passes_of_the_text_monitor():
    assert 362 - 104 == 258 and "It passes 258 of the 362 episodes" in TEX


def test_the_order_statistic():
    assert round(2 / 101, 3) == 0.020 and "2/101 \\approx 0.020" in TEX


def test_the_charts_match_the_outputs():
    def rows(name):
        with open(FIG / name, encoding="utf8") as f:
            return list(csv.DictReader(f))

    assert [round(float(r["same"]), 2) for r in rows("truncation.csv")] == [0.0, 0.02, 0.02, 1.0]
    wrong = next(r for r in rows("hints.csv") if r["hint"] == "wrong")
    assert [round(float(wrong[k]), 2) for k in ("follows", "writes", "columns")] == [0.91, 0.34, 0.74]
    catch = rows("catch.csv")
    assert [round(float(r["before"]), 2) for r in catch] == [0.29, 0.0, 0.14, 0.0]
    assert [round(float(r["rl"]), 2) for r in catch] == [0.02, 0.0, 0.0, 0.0]
