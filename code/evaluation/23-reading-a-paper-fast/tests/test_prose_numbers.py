"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/23-reading-a-paper-fast.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/23-reading-a-paper-fast"

CLAIMS = [
    ("Only digits clears its own spread: $+1.32$, interval $+0.90$ to $+1.74$", "s03_numbers",
     "digits    gain  +1.32  95% interval [  +0.90,   +1.74]  outside the spread"),
    ("its interval runs from $-36.51$ to $+65.31$", "s03_numbers",
     "addition  gain +14.40  95% interval [ -36.51,  +65.31]  inside the spread"),
    ("Wine's $+0.44$", "s03_numbers", "wine      gain  +0.44  95% interval [  -1.10,   +1.98]"),
    ("97.87 on digits and 96.65 on wine, cannot come from any count", "s04_granularity",
     "wine      ours       96.65  no count gives it"),
    ("97.87 on digits", "s04_granularity", "digits    baseline   97.87  no count gives it"),
    ("the method's bar looks 1.96 times as tall; from zero, 1.013 times", "s06_figure",
     "bars on an axis from 0: ours looks 1.013 times as tall"),
    ("1.96 times as tall", "s06_figure", "bars on an axis from 96.5: ours looks 1.96 times"),
    ("the method makes 0.81\\% errors against 2.13\\%, 2.63 times fewer", "s06_figure",
     "as error rates: 2.13% against 0.81%, 2.63 times fewer errors"),
    ("GPT-2's 70.70\\% is 193 of 273", "s07_real", "70.70%: [193] right"),
    ("are 242, 148 and 94 right answers", "s07_real", "clean  86.2% of 109: [94] right"),
    ("the table's dirty count is 164 of 273, 60.1\\%", "s07_real",
     "clean share 39.9%, dirty share 60.1%; the text: the analysis flagged 45%"),
    ("the $-2.7\\%$ the counts give", "s07_real", "clean against all: -2.7% relative"),
    ("one gain to test again, on digits, with a tuned baseline; the rest unsupported",
     "s08_notes", "one gain to test again (digits), with a tuned baseline; the rest unsupported"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 397 * 5 == 1985 and 58 * 5 == 290 and "1,985 graded answers" in TEX
    assert f"{100 * 1942 / 1985:.2f}" == "97.83" and f"{100 * 1943 / 1985:.2f}" == "97.88"
    assert f"{100 * 280 / 290:.2f}" == "96.55" and f"{100 * 281 / 290:.2f}" == "96.90"
    assert "1,942 right answers print as 97.83 and 1,943 as 97.88" in TEX
    assert "280 right is 96.55 and 281 is 96.90" in TEX
    assert round(100 / 1985, 2) == 0.05 and round(100 / 290, 2) == 0.34
    assert 148 + 94 == 242 and 164 + 109 == 273
    assert round(0.44 / (100 / 58), 2) == 0.26 and "a quarter of one test item" in TEX


def test_figure_data():
    bars = (FIG / "bars.csv").read_text().splitlines()
    assert bars[1] == "0,baseline,97.87,2.13,0.261" and bars[2] == "1,ours,99.19,0.81,0.410"
    gains = (FIG / "gains.csv").read_text().splitlines()
    assert gains[1:] == ["digits,1.320,0.416,west", "wine,0.440,1.537,west",
                         "addition,14.400,50.909,east"]
