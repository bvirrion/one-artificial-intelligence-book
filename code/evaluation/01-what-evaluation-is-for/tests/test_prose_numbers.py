"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/01-what-evaluation-is-for.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/01-what-evaluation-is-for"

CLAIMS = [
    ("Version~A scores 0.842 and version~B 0.858", "s01_two_versions", "version A  suite score 0.842"),
    ("Version~A scores 0.842 and version~B 0.858", "s01_two_versions", "version B  suite score 0.858"),
    ("B is ahead by 0.017, ten tasks of 600", "s02_fresh_items", "B - A +0.017"),
    ("B's lead runs from $-0.010$ to $+0.030$", "s02_fresh_items", "draw 3  A 0.857  B 0.847  B - A -0.010"),
    ("B's lead runs from $-0.010$ to $+0.030$", "s02_fresh_items", "draw 2  A 0.825  B 0.855  B - A +0.030"),
    ("A scores 0.898 on it and 0.825 on draw~2", "s02_fresh_items", "draw 5  A 0.898  B 0.903"),
    ("both fall to 0.142 and 0.105, and A leads", "s03_wordings", "held-out wordings  A 0.142  B 0.105  B - A -0.037"),
    ("B by 0.017, B by 0.033, A by 0.037", "s03_wordings", "held-out words     A 0.692  B 0.725  B - A +0.033"),
    ("On the first draw the rule ships B", "s05_decision", "margin 0.01  ->  ship B"),
    ("B's lead has a mean of 0.011 and a standard deviation of 0.017", "s06_noise",
     "B - A  mean +0.011  sd 0.017  min -0.020  max +0.045"),
    ("The rule ships B on 11 draws of 20", "s06_noise", "B ahead on 13 draws of 20; the rule ships B on 11"),
    ("Each version's own score has a spread of 0.021", "s06_noise", "A      mean +0.834  sd 0.021"),
    ("Over all 12\\,000 tasks B leads by 0.0107", "s07_cannot_decide", "B - A over all 12000 tasks: +0.0107"),
    ("cut the lead's spread from 0.0218 to 0.0049", "s07_cannot_decide", "  300 tasks  sd of B - A 0.0218"),
    ("cut the lead's spread from 0.0218 to 0.0049", "s07_cannot_decide", " 6000 tasks  sd of B - A 0.0049"),
    ("B leads SMALL by 0.401 on average and by at least 0.345 on every draw", "s08_can_decide",
     "B - SMALL  mean +0.401  sd 0.024  min +0.345"),
    ("The rule ships B on all twenty", "s08_can_decide", "the rule ships B on 20 draws of 20"),
    ("B leads on plurals by 0.043 and on last words by 0.012", "s09_what_it_measures",
     "plural         2000  0.706  0.749  +0.043"),
    ("A leads on sums by 0.008", "s09_what_it_measures", "add            2000  0.891  0.883  -0.008"),
    ("For the spelling helper B leads by 0.023", "s10_reweight", "spelling helper    A 0.784  B 0.806  B - A +0.023"),
    ("For the calculator A leads by 0.006", "s10_reweight", "pocket calculator  A 0.913  B 0.907  B - A -0.006"),
    ("The best of them reaches 0.142, against a bar of 0.5", "s11_no_decision", "A  held-out wordings 0.142  ready: no"),
    ("$+0.011$ with a spread of 0.017", "s12_card", "B - A over 20 draws: mean +0.011, sd 0.017"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_ratio_and_shares():
    assert round(0.0218 / 0.0049, 1) == 4.4 and "falls by a factor of 4.4" in TEX
    assert round(0.043 / 6, 4) == 0.0072 and "$0.043/6 = 0.0072$" in TEX


def test_figure_data_matches_the_outputs():
    draws = (FIG / "draws.csv").read_text(encoding="utf8").splitlines()[1:]
    assert len(draws) == 20 and sum(float(r.split(",")[3]) >= 0.01 for r in draws) == 11
    fams = {r.split(",")[1]: r.split(",")[2:] for r in (FIG / "families.csv").read_text().splitlines()[1:]}
    assert fams["plural"] == ["0.7060", "0.7490"]
