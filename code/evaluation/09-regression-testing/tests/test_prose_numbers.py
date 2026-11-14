"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/09-regression-testing.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/09-regression-testing"

CLAIMS = [
    ("B scores 0.839 on the golden set: from 0.618 on last words to 1.000", "s01_golden",
     "all           0.839 [0.826, 0.852]  n 3000"),
    ("B scores 0.839 on the golden set: from 0.618 on last words to 1.000", "s01_golden",
     "last_word     0.618 [0.575, 0.661]  n 500"),
    ("The fingerprint, \\texttt{dd650a48dfdf}", "s01_golden", "fingerprint dd650a48dfdf"),
    ("248 items go from right to wrong and 195 from wrong to right", "s02_diff",
     "all                    2362           248           195           195"),
    ("the paired difference is $-0.018$", "s02_diff",
     "candidate - B: -0.018 [-0.031, -0.004]  p 0.0117  n 3000  discordant 195/248"),
    ("the largest loss is plurals, 4.2 points", "s03_gate",
     "plural        released 0.730  candidate 0.688  drop +0.042  ok"),
    ("The gate passes.", "s03_gate", "gate: PASS"),
    ("the candidate is 11 points worse, $p = 0.007$; it loses 35 items and gains 16", "s04_slice",
     "candidate - B: -0.110 [-0.190, -0.031]  p 0.00675  n 172  discordant 16/35"),
    ("it now writes ``accuracts'' for the plural of ``accuracy''", "s04_slice",
     "Plural of accuracy     B 'accuracies'   candidate 'accuracts'"),
    ("Plurals in \\emph{-s} lose 6.5 points at $p = 0.041$", "s05_slices",
     "plural -s          n 200  B 0.690  candidate - B -0.065  p 0.041  McNemar p 0.06"),
    ("with $p = 0.0067$ against a first threshold", "s05_slices",
     "plural -y to -ies  n 172  B 0.610  candidate - B -0.110  p 0.0067  McNemar p 0.011  REGRESSION"),
    ("fails the unchanged released version on 16 runs of 20", "s06_flaky",
     "unchanged B fails the gate on 16 of 20 runs"),
    ("the score on file, 0.792, was itself a high draw", "s06_flaky",
     "released B at temperature 0.7, seed 0: 0.792"),
    ("which goes from 0.745 to 0.792 here", "s06_flaky", "seed 12 0.745 FAIL"),
    ("B's spread between seeds is 0.0133", "s07_tolerance",
     "B over 21 seeds: mean 0.773, sd 0.0133; candidate 0.741"),
    ("$1.645 \\times \\sqrt{2} \\times 0.0133 = 0.031$", "s07_tolerance",
     "tolerance at 5% false alarms: 1.645 x sqrt(2) x sd = 0.031"),
    ("a tolerance of 0.03 alarms on 5.5\\%", "s07_tolerance",
     "   0.03              0.055                  0.600"),
    ("at 0.01, 32\\% of pairs of unchanged runs", "s07_tolerance",
     "   0.01              0.319                  0.900"),
    ("it catches 54\\% of the candidate's pairs against 60\\%, and its false alarms, 8.3\\%",
     "s08_mcnemar_gate", "McNemar gate, one-sided 0.05: false alarms 0.083, detections 0.538"),
    ("79 items change grade, 44 one way and 35 the other", "s08_mcnemar_gate",
     "e.g. B seed 0 against seed 1: 44 items lost, 35 gained, p 0.37"),
    ("the 2\\,422 seen words whose plural takes \\emph{-s}", "s09_plant",
     "pool: 2422 items; B 0.630 at seed 0, 0.614 at seed 1"),
    ("A slice of 100 catches a 10-point drop one time in three", "s09_plant",
     "       100            0.04            0.32            0.93"),
    ("A slice of 50 items is decoration: it catches a 20-point drop half the time", "s09_plant",
     "        50            0.02            0.14            0.48"),
    ("With 24 slices tested at 0.05 each, 81\\% of unchanged releases alarm. With Holm, 5\\%, and the "
     "planted drop is caught 17\\% of the time instead of 70\\%", "s10_budget",
     "    24                           0.81       0.05                       0.70  0.17"),
    ("the 7\\% at 7 and 12 slices", "s10_budget",
     "     7                           0.37       0.07                       0.70  0.36"),
    ("The add-with-carry slice could not have seen a drop under 26 points", "s11_gate_report",
     "slice add, carry         n  45  +0.022  p 0.77   sees drops of 0.26"),
    ("the candidate is 1.8 points worse overall, $p = 0.012$", "s11_gate_report",
     "golden set, paired                -0.018 [-0.031, -0.004]  p 0.012  (no rule)"),
    ("The verdict is BLOCK", "s11_gate_report", "verdict: BLOCK"),
]


@pytest.mark.parametrize("phrase,stem,line", CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 248 + 195 + 195 == 638 and "638 replies of 3\\,000, a version flip rate of 21\\%" in TEX
    assert round(0.839 * 3000) == 2517 and round(248 / 2517, 2) == 0.10
    assert round((195 - 248) / 3000, 3) == -0.018
    assert round(27 * 0.110 / 500, 3) == 0.006 and "about 0.6 points, one seventh" in TEX
    assert round(1 - 0.95**7, 1) == 0.3 and 0.0067 < 0.05 / 7 and round(0.05 / 7, 4) == 0.0071
    assert round(1 - 0.8**3, 2) == 0.49 and round(0.773 - 0.741, 3) == 0.032
    assert 44 + 35 == 79 and "79 items change grade" in TEX


def test_golden_plural_slice_count():
    import sys
    sys.path.insert(0, str(HERE / "steps"))
    from gate import CONSONANT_Y, golden
    n = sum(it.meta["family"] == "plural" and it.prompt.split()[-1][-2:] in CONSONANT_Y
            for it in golden().items)
    assert n == 27 and "holds 27 of these words among its 500" in TEX


def test_figure_data_matches_the_outputs():
    scores = (FIG / "scores.csv").read_text()
    assert "plural -y to -ies,1,0.6105,0.5000" in scores and "plural,0,0.7300,0.6880" in scores
    assert (FIG / "tolerance.csv").read_text().splitlines()[4] == "0.03,0.055,0.600"
    assert (FIG / "detection.csv").read_text().splitlines()[3] == "100,0.04,0.32,0.93"
