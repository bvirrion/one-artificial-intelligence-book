"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/22-project-how-seeds-flip-a-conclusion.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/22-project-how-seeds-flip-a-conclusion"

CLAIMS = [
    ("B leads by 0.50 points on digits, ties on wine and leads by 83.33 points on addition",
     "s01_claim", "addition     12.00   95.33  +83.33"),
    ("On digits B leads by 1.05 points with an interval from 0.15 to 2.10", "s02_rebuild",
     "digits   B - A +1.05 [+0.15, +2.10]; rates 0.01 and 0.01; seed sd of A 0.25"),
    ("the seed standard deviation is 30.35 points", "s02_rebuild", "seed sd of A 30.35"),
    ("the rate falls from 0.133 with one seed to 0.052 with twenty", "s03_seeds",
     "digits      0.133  0.122  0.108  0.089  0.070  0.052"),
    ("0.137, 0.137 and 0.133 for the three sizes", "s04_draws",
     "digits    1 seed 0.137 0.137 0.133   20 seeds 0.161 0.110 0.052"),
    ("0.86 to 1.23 against 0.15 to 2.10", "s04_draws",
     "digits    +1.05  seeds only [+0.86, +1.23]  both [+0.15, +2.10]"),
    ("tuning B alone raises the reversal rate to 0.751 and tuning A alone lowers it to 0.181",
     "s05_budget", "addition  1 seed   0.471   0.751   0.181   0.470   0.484"),
    ("says B 77.2\\% of the time", "s06_all",
     "digits    says B  77.2%   says A  13.1%   tie   9.7%"),
    ("it says B 75.2\\% of the time", "s06_all",
     "addition  says B  75.2%   says A  24.6%   tie   0.2%"),
    ("B beats A on digits by 1.05 points", "s07_corrected",
     "digits     +1.05 [ +0.15,  +2.10]  says B"),
    ("its fresh estimate is $+20.37$", "s08_acceptance",
     "addition  claimed  -1.15 [-20.18, +17.85]  fresh +20.37  FAILS"),
    ("digits gives $+0.98$ on the fresh seeds", "s08_acceptance",
     "digits    claimed  +1.05 [ +0.15,  +2.10]  fresh  +0.98  holds"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 3 * 2 * 4 * 20 == 480 and "480 in the grid and 80 on fresh seeds" in TEX
    assert round(0.161 / 0.052, 1) == 3.1 and "triples the reversal rate" in TEX


def test_figure_data():
    seeds = (FIG / "seeds.csv").read_text().splitlines()
    assert seeds[1] == "1,0.1325,0.3210,0.4845" and seeds[-1] == "20,0.0525,0.4880,0.3430"
    assert len((FIG / "surface.csv").read_text().splitlines()) == 1 + 36
    tables = (FIG / "tables.csv").read_text().splitlines()
    assert tables[1].startswith("0,digits,0.504,1.045") and tables[3].startswith("2,addition,83.333")
