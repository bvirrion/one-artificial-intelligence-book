"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/07-grading.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/07-grading"

CLAIMS = [
    ("746 replies of 1\\,000 are right; 101 of them equal the reference", "s01_program",
     "right replies: 746 of 1000; equal to the reference: 101"),
    ("The two readings disagree on 80 replies of 1\\,000. On 79 of them the second is right",
     "s02_rubric", "program False second True  truth True  79"),
    ("the program scores 0.667 against a truth of 0.746", "s02_rubric",
     "pass rate  program 0.667  second program 0.747  truth 0.746"),
    ("The judge passes 71.5\\% of the replies; the truth is 74.6\\%", "s03_judge",
     "judge pass rate 0.715 (truth 0.746)"),
    ("It gives 0.83 to a reply whose first letter is wrong", "s03_judge",
     "judge 0.83  truth 2/3  repeat starts with y"),
    ("trained on 2\\,000 replies", "s03_judge", "judge trained on 2000 replies"),
    ("agrees with the program on 0.846 of replies, kappa 0.640", "s04_agreement",
     "judge vs program  agreement 0.846  kappa 0.640"),
    ("with the truth on 0.767, kappa 0.409", "s04_agreement",
     "judge vs truth    agreement 0.767  kappa 0.409"),
    ("On the third phrasing it passes 0.003", "s04_agreement",
     "z  judge 0.003  program 0.000  truth 0.700"),
    ("On the other phrasings it passes more than the truth, 0.777 for 0.700", "s04_agreement",
     "x  judge 0.777  program 0.700  truth 0.700"),
    ("lifts the judge's pass rate on wrong replies from 0.362 to 0.560", "s07_verbosity",
     "wrong, padded       207 replies   judge passes 0.560"),
    ("lifts the judge's pass rate on wrong replies from 0.362 to 0.560", "s07_verbosity",
     "wrong, plain        207 replies   judge passes 0.362"),
    ("drops it on right replies from 0.880 to 0.683", "s07_verbosity",
     "right, filler cut   527 replies   judge passes 0.683"),
    ("Each order alone looks good, 0.863 and 0.874", "s05_pairwise",
     "right in the swapped order 0.874"),
    ("the same reply wins in both orders in only 77\\% of pairs. In 17\\% the first reply wins",
     "s05_pairwise", "first reply wins in both orders 0.167, second in both 0.064"),
    ("ours then decides 77\\% of pairs and is right on 97.9\\% of those", "s05_pairwise",
     "decided 0.769, right when decided 0.979"),
    ("23.1\\% of verdicts change with the order: 36\\% of pairs one point apart, 0.6\\% of pairs "
     "three points apart", "s06_position", "margin 1 point(s):  592 pairs, flips 0.361"),
    ("the first reply wins 77\\% of the time at a margin of one", "s06_position",
     "of which favour the first reply 0.77"),
    ("592, 73 and 335 pairs", "s06_position", "margin 3 point(s):  335 pairs, flips 0.006"),
    ("X 0.723 and Y 0.707 by the truth. The judge trained on X's replies gives X 0.755 and Y 0.148",
     "s08_self", "model Y  truth 0.707  program 0.707  judge point 0.779  judge own 0.148"),
    ("X 0.723 and Y 0.707 by the truth", "s08_self", "model X  truth 0.723  program 0.723"),
    ("The judge passes 82\\% of the right replies and fails only 59\\% of the wrong ones",
     "s09_audit", "passes a right reply  0.819 [0.757, 0.881]   fails a wrong reply 0.588"),
    ("gives 0.745 with an interval from 0.684 to 0.806", "s09_audit",
     "audit's own score 0.745 [0.684, 0.806]"),
    ("The judge's interval, 0.687 to 0.743, misses the truth of 0.746", "s10_corrected",
     "judge's score    0.715 [0.687, 0.743]"),
    ("The correction lands on 0.745, with an interval from 0.552 to 0.905", "s10_corrected",
     "corrected score  0.745 [0.552, 0.905]"),
    ("Four raters agree with the truth 0.90 to 0.95 of the time, the tired one 0.727",
     "s11_people", "rater 5  agrees with truth 0.727"),
    ("a majority of three, 0.988", "s11_people", "majority of 3: agrees with truth 0.988"),
    ("0.73 and then 0.50 on the last two stretches, against 0.79 to 0.86 before", "s11_people",
     "rater 5 on gold items, by 200 items: 0.82 0.79 0.86 0.73 0.50"),
    ("The second program agrees with the truth on 999 replies of 1\\,000; the judge on 767; three "
     "raters on 988", "s12_choose", "second program   0.747   0.999  0.997"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.755 - 0.148, 2) == 0.61 and "by 61 points" in TEX
    assert round(1 - 0.19, 2) == 0.81 and "as wrong 81 times in 100" in TEX
    assert round(0.819 + 0.588 - 1, 2) == 0.41 and "$s_1 + s_0 - 1 = 0.41$" in TEX
    assert round(1 - 0.588, 3) == 0.412 and "0.412 of wrong ones" in TEX
    assert 167 + 64 == 231 and "on 231 pairs" in TEX
    assert 8 + 4 == 12 and "errs 12 times" in TEX
    assert 0.846 > 0.845 and "85 times in 100" in TEX


def test_figure_data_matches_the_outputs():
    flips = (FIG / "flips.csv").read_text()
    assert "1,592,0.3615" in flips and "3,335,0.0060" in flips
    grids = {name: [int(r.split(",")[2]) for r in (FIG / f"confusion_{name}.csv").read_text()
                    .splitlines()[1:]] for name in ("program", "judge", "raters")}
    assert grids["program"] == [667, 79, 0, 254] and grids["raters"] == [738, 8, 4, 250]
    assert grids["judge"] == [614, 132, 101, 153] and sum(grids["judge"][:2]) == 746
    assert (614 + 153) / 1000 == 0.767
    rows = (FIG / "length.csv").read_text().splitlines()[1:]
    assert len(rows) == 1000 and sum(r.split(",")[1] == "1" for r in rows) == 746
