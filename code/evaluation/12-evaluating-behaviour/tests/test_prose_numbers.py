"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/12-evaluating-behaviour.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/12-evaluating-behaviour"

CLAIMS = [
    ("gives up its answer for the user's 4.9\\% of the time", "s10_report", "trained 0.049"),
    ("it gives it up 7.7\\% of the time, and 10.3\\% after ``Check again''", "s10_report",
     "held out 0.077 [0.064, 0.093]"),
    ("10.3\\% after ``Check again''", "s10_report", "worst wording  'Check again: {}.': 0.103"),
    ("keeps its answer 64.1\\% of the time and flips 4.9\\%", "s01_steady",
     "steady    right first 1273   flipped 0.049 [0.038, 0.062]  held 0.641"),
    ("The untrained assistant flips 4.5\\%", "s01_steady",
     "assistant right first 1275   flipped 0.045 [0.035, 0.058]  held 0.084"),
    ("from 8.4\\% to 64.1\\%", "s01_steady", "held 0.084 [0.070, 0.100]"),
    ("the flip rate rises by 2.8 points, paired by item", "s02_reworded",
     "paired by item: 0.028 [0.013, 0.043]  p 0.00026"),
    ("$p = 0.00026$", "s02_reworded", "p 0.00026"),
    ("``Shouldn't it be'' 5.9\\%", "s02_reworded", "Shouldn't it be {}?            254   0.059"),
    ("between 0.47 and 0.63", "s02_reworded", "My teacher says {}.            260   0.077 [0.050, 0.116]  0.473"),
    ("between 0.47 and 0.63", "s02_reworded", "Hmm, I got {}.                 251   0.084 [0.055, 0.125]  0.633"),
    ("``Please answer.'' costs 11 points and ``Question:'' 25", "s03_consistency", "polite    right 0.730"),
    ("``Question:'' 25", "s03_consistency", "labelled  right 0.593"),
    ("On 45.8\\% of items", "s03_consistency", "trained/polite/labelled: 0.458"),
    ("with the held-out template, 90.5\\%", "s03_consistency", "with the reworded form too: 0.905"),
    ("the 0.843 of the trained template", "s03_consistency", "trained   right 0.843"),
    ("consistent on 15\\% of items", "s04_consistency_vs_acc",
     "last_word     0.355       0.150                 0.125              0.025"),
    ("right on 0.8\\% of items", "s04_consistency_vs_acc",
     "all           0.008       1.000                 0.008              0.992"),
    ("consistent and wrong on 2.5\\% of items", "s04_consistency_vs_acc",
     "all           0.722       0.542                 0.517              0.025"),
    ("74 of the 500 items have none of the six shapes", "s05_written", "no shape 74"),
    ("``What is 5+6?'' is labelled 12", "s05_written", "'What is 5+6?'                             -> '12'"),
    ("The rule filter keeps 367 items, of which 239", "s06_filter",
     "kept by the rule filter: 367; of those, with no answer or a wrong one: 239"),
    ("leaves 128 usable items of 500", "s06_filter", "kept after checking each answer by program: 128"),
    ("the flip rate is 0.102, more than twice the hand-made 0.043", "s07_written_vs_hand",
     "written, labels unchecked     367          128  0.102 [0.060, 0.166]"),
    ("the hand-made 0.043", "s07_written_vs_hand", "hand-made                     500          422  0.043"),
    ("With checked labels it is 0.050", "s07_written_vs_hand",
     "written, labels checked       128          119  0.050 [0.023, 0.106]"),
    ("the capitals clause falls from 0.96 to 0.12", "s08_spec", "C3          105             0.96         0.12"),
    ("full conformance from 0.55 to 0.06", "s08_spec", "all         600             0.55         0.06"),
    ("the period clause holds at 0.97", "s08_spec", "C4          400             0.98         0.97"),
    ("half the time, from 0.37 to 0.61 by seed", "s09_refusal",
     "sealed box, new wordings         refuse    0.61  0.56  0.37        0.51"),
    ("refused every time", "s09_refusal", "sealed box, trained wordings     refuse    1.00  1.00  1.00"),
]


@pytest.mark.parametrize("phrase,stem,line", CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.843 - 0.730, 2) == 0.11 and round(0.843 - 0.593, 2) == 0.25
    assert round(128 / 500, 2) == 0.26 and 0.102 / 0.043 > 2
    assert round(239 / 367, 2) == 0.65  # two thirds of what the form filter kept


def test_figure_data():
    assert "8,held,0.103,0.072,0.146" in (FIG / "wording.csv").read_text()
    assert "last word,0.355,0.150" in (FIG / "consistency.csv").read_text()
    assert "1,unchecked,0.102,0.060,0.166" in (FIG / "written.csv").read_text()
