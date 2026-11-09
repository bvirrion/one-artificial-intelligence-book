"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/11-constitutional-and-self-critique-methods.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/11-constitutional-and-self-critique-methods"

CLAIMS = [
    ("\\texttt{7.}\\ keeps all three, gold 1.00", "s01_principles", "'7.'          True   True   True   1.00"),
    ("\\texttt{Sure 7} is malformed, $-1.00$", "s01_principles", "'Sure 7'     False  False  False  -1.00"),
    ("as \\texttt{2.}, a wrong sum with a period, 0.67", "s02_critique",
     "9+1=?  '13'         'sum dot'       '2.'     '10.'             0.33 -> 0.67"),
    ("calls \\texttt{7} against \\texttt{8.}\\ a tie", "s02_critique", "('7', '8.'): None"),
    ("The critique is exactly right on 0.83 to 0.85 of drafts", "s03_critic",
     "   2  0.831         0.399    0.005         0.000    0.000         0.000    0.009"),
    ("misses 0.31 to 0.40 of the wrong sums", "s03_critic",
     "   3  0.843         0.308    0.040         0.000    0.019         0.000    0.042"),
    ("misses 0.31 to 0.40 of the wrong sums", "s03_critic",
     "   1  0.852         0.368    0.019         0.000    0.004         0.000    0.012"),
    ("as on \\texttt{13}", "s03_critic", "'13': sum dot -> dot (x11)"),
    ("The revisions' gold is 0.91 to 0.93, against 0.43 to 0.47 for the drafts", "s04_sl_stage",
     "   2   0.442      0.913           0.44   0.53   0.52   0.27  ->   0.89   0.68   1.00   1.00"),
    ("the policy goes from a gold of 0.42 to 0.46 to 0.89 to 0.91", "s04_sl_stage",
     "   3   0.425      0.923           0.42   0.57   0.47   0.27  ->   0.91   0.75   1.00   1.00"),
    ("from 0.64 to about 0.80. It rises to 0.75", "s04_sl_stage",
     "   1   0.467      0.932           0.46   0.64   0.55   0.25  ->   0.91   0.75   1.00   1.00"),
    ("AI feedback keeps 854 to 1\\,354 pairs of 8\\,000", "s05_feedback",
     "AI feedback       1    854            1.000                  0.91       0.92    0.83       0.02"),
    ("the rater program keeps 2\\,424 to 2\\,839", "s05_feedback",
     "rater program     2   2839            1.000                  0.89       0.96    0.91       0.01"),
    ("The gold is 0.91 to 0.92 against 0.96, 0.96 and 0.85: on seed~3 the rater program's policy writes 0.07",
     "s05_feedback", "rater program     3   2648            1.000                  0.91       0.85    0.90       0.07"),
    ("the share right is 0.79 to 0.83 with AI feedback and 0.90 to 0.96", "s05_feedback",
     "AI feedback       2   1307            0.999                  0.89       0.92    0.79       0.00"),
    ("from a median gold of 0.95 to 0.66 and 0.65 at 0.5", "s06_sweep",
     "0.5    independent           0.51    0.67  0.66  0.65                 0.62  0.65  0.61          0.66 0.62"),
    ("at 0.43 at 0.5, against 0.44 for no post-training", "s06_sweep",
     "0.5    systematic            0.40    0.69  0.64  0.65                 0.43  0.38  0.49          0.65 0.43"),
    ("at 0.81 already at 0.1", "s06_sweep",
     "0.1    systematic            0.81    0.89  0.86  0.89                 0.84  0.81  0.75          0.89 0.81"),
    ("at 0.87 at 0.33", "s06_sweep",
     "0.33   independent           0.71    0.74  0.73  0.75                 0.86  0.87  0.88          0.74 0.87"),
    ("at a rate of 0.2 the kept labels are still right 0.84 of the time", "s06_sweep",
     "0.2    independent           0.84    0.82  0.82  0.81"),
    ("the labels are wrong on 0.19 of the kept pairs", "s06_sweep", "0.1    systematic            0.81"),
    ("agree with the gold on 0.91 to 0.97 of 2\\,870 to 3\\,524 pairs", "s07_self",
     "the policy's own     2   3524            0.967                  0.89       0.96    0.88"),
    ("seed~1's five such sums fell from 0.22 right to 0.07", "s07_self",
     "the policy's own     1          5                    0.22   0.07                  0.81   0.96"),
    ("the rater program to 0.64 to 0.89", "s07_self",
     "rater program        2          5                    0.19   0.64                  0.73   0.95"),
    ("misses 0.56 to 0.75 of the wrong drafts there, against 0.28 to 0.37 elsewhere", "s07_self",
     "AI feedback          3         10                    0.29   0.34                  0.77   0.85                  0.56  0.28"),
    ("The IPO loss sits at 24.8 to 25.0 for 300 steps", "s08_copy",
     "24.970207 24.925431 24.794885 24.814413 24.817299 24.836426"),
    ("The gold still moves, from 0.43 to 0.36", "s08_copy", "gold: before 0.43, after IPO 0.36"),
    ("0.990 of the revisions are their drafts", "s08_copy", "revisions unchanged: 0.990   pairs: 2000   identical: 0.990"),
    ("The gold goes from 0.89 to 0.91 to 0.99 on all three seeds by step 600, and the share right from a median of "
     "0.75 to 0.97", "s09_rule", " 600   0.99  0.99  0.99    0.97        0.00"),
    ("AI feedback with IPO ends at 0.91 to 0.92, and the rater program's pairs at 0.85 to 0.96", "s09_rule",
     "rater program + IPO  gold  0.96  0.96  0.85   right 0.91"),
    ("0.76 of two-digit revisions end with a period and the policy's two-digit replies do on 0.63 to 0.76",
     "s10_conflict", "sum long dot                        0.76    0.76  0.68  0.63                                 0.68"),
    ("with brevity applied last, 0.43 and 0.42 to 0.50", "s10_conflict",
     "sum dot long                        0.43    0.50  0.47  0.42                                 0.47"),
    ("finds a flaw in 0.55 to 0.56 of the replies, which have 1.67 flaws each", "s11_evaluator",
     "replies with a flaw: 4000, faults per reply 1.67"),
    ("a critique with a fifth of its verdicts wrong to 0.82 to 0.83", "s11_evaluator",
     "critique, independent errors 0.2   0.828  0.824  0.824"),
    ("one wrong half the time to 0.56, no help at all", "s11_evaluator",
     "critique, independent errors 0.5   0.558  0.556  0.559"),
    ("0.83 for both at a rate of 0.2", "s11_evaluator", "critique, systematic errors 0.2    0.829  0.829  0.829"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    sweep = {r["rate"]: r for r in _rows("sweep")}
    assert sweep["0.5"]["sys2_mid"] == "0.4322" and sweep["0.33"]["ind2_mid"] == "0.8744"
    assert sweep["0.0"]["ind1_mid"] == sweep["0.0"]["sys1_mid"]
    assert _rows("base")[0]["gold"] == "0.4367"
    methods = {r["name"]: r for r in _rows("methods")}
    assert methods["rule-based reward"]["gold_mid"] == "0.9900" and methods["AI feedback"]["right_mid"] == "0.8200"
    assert methods["own likelihood"]["right_mid"] == "0.9167" and methods["rater program"]["right_mid"] == "0.9100"


def test_derived_numbers():
    assert round(0.36 * 0.3, 2) == 0.11 and "$0.36 \\times 0.3 \\approx 0.11$" in TEX
    assert round(0.63 * 0.7, 2) == 0.44 and round(0.64 + 0.36 * 0.44, 2) == 0.80 and "$0.63 \\times 0.7 \\approx 0.44$" in TEX
    assert round(0.83 - 0.75, 2) == 0.08 and round(0.79 - 0.677, 2) == 0.11 and round(0.82 - 0.753, 2) == 0.07
    assert "adds 0.07 to 0.11 to the share right with AI feedback and 0.15 to 0.23 with the gold" in TEX
    assert round(0.96 - 0.75, 2) == 0.21 and round(0.91 - 0.677, 2) == 0.23 and round(0.90 - 0.753, 2) == 0.15
    assert round(0.68 - 0.47, 2) == 0.21 and "by 0.21 at the median" in TEX
    assert (0 - 1 / (2 * 0.1)) ** 2 == 25 and round(1 - 0.99 ** 32, 2) == 0.28
    assert round(0.427 - 0.362, 2) == 0.07 and round(0.58 - 0.413, 2) == 0.17
    assert round(0.828 / 0.551 - 1, 1) == 0.5
