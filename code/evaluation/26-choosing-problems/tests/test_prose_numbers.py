"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/26-choosing-problems.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/26-choosing-problems"

CLAIMS = [
    ("about 8.3 complete projects and 0.83 good results", "s01_projects",
     "about 8.3 complete projects, 0.83 good results expected"),
    ("0.85 results a year, close to the formula's 0.83", "s02_naive",
     "mean 0.85, sd 0.88, years with none 40.5%"),
    ("The test kills 73\\% of ideas", "s03_kill", "73% of ideas killed"),
    ("2.45 results a year against 0.85, 2.97 times", "s03_kill", "ratio: 2.97"),
    ("Killing gives 1.32 results a year against 0.84", "s04_sunk",
     "kill at the milestone on a bad signal    1.32"),
    ("spends 49\\% of the year, 123 days", "s04_sunk", "49% of the year, 123 days"),
    ("loses the 20\\% of good ideas", "s04_sunk", "loses the 20% of good ideas"),
    ("The test is worth 0.063 results, 18.9 days of work", "s05_voi",
     "0.0630 results, or 18.9 days of work"),
    ("18.8 days by simulation", "s05_voi", "costs under 18.8 days"),
    ("$-0.033$ results run blind and $+0.051$ tested first", "s05_voi",
     "run it -0.033, test it first +0.051"),
    ("from 0.1 to 0.297, three times", "s06_taste", "from 0.1 to 0.297 (3.0 times)"),
    ("0.95 and 0.90, gives 3.63", "s06_taste", "at a prior of 0.1: 3.63"),
    ("the test gives 4.02 results a year", "s06_taste", "  0.20            1.67        4.02"),
    ("one good idea in five does worse", "s07_cases",
     "sensitivity 0.2: test first 0.71 against 0.83"),
    ("only above a sensitivity of 0.237", "s07_cases", "sensitivity of 0.237"),
    ("All long shots: 3.63 a year against 2.51", "s08_portfolio",
     "      100%          3.63  7.32               78.4%       28.0%"),
    ("78\\% of years with nothing and 28\\%", "s08_portfolio", "78.4%       28.0%"),
    ("the value rises from 2.51 to 2.68 a year", "s08_portfolio",
     "       20%          2.68  3.27                9.6%"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.9 * 0.8, 2) == 0.72 and "72\\%" in TEX
    a = 0.5 + 1 / (2 * 30 * 0.9)  # accuracy at which a one-day test breaks even
    assert round(a, 2) == 0.52 and "about 0.52" in TEX
    assert round(4.02 / 0.83, 1) == 4.8 and "almost five times" in TEX
    assert (round(0.03 * 15, 2), 0.3) == (0.45, 0.3) and "0.45 against 0.3" in TEX
    assert "below a sensitivity of 0.49" in TEX
    for d in (10.8, 16.2, 21.6):
        assert f"{d}" in TEX


def test_figure_data():
    acc = (FIG / "accuracy.csv").read_text().splitlines()
    assert acc[0] == "accuracy,run,kill,nokill" and acc[9].startswith("0.90,0.8333,3.5156")
    sim = (FIG / "simulated.csv").read_text().splitlines()
    assert sim[5] == "0.90,3.5035"
    assert (FIG / "breakeven.csv").read_text().splitlines()[1:] == [
        "0.7,10.80,0", "0.8,16.20,0", "0.9,21.60,0"]
