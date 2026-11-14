"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/20-ablations-and-causal-claims.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/20-ablations-and-causal-claims"

CLAIMS = [
    ("its accuracy drops by 0.10 points. Remove its confidence penalty and it drops by 0.13. "
     "Remove both and it drops by 0.57", "s03_redundant", "both                    98.37   +0.57"),
    ("worth 0.97 points, with an interval from 0.67 to 1.27", "s01_recipe",
     "gain +0.97 [+0.67, +1.27] points"),
    ("Only smoothing's drop, 0.43 points", "s02_leave_one_out",
     "smooth        98.37   +0.43  [+0.17, +0.69]"),
    ("The four drops add up to 0.93", "s02_leave_one_out",
     "sum of the four drops +0.93; full recipe over bare +0.97"),
    ("loses 0.10 or 0.13 points", "s03_redundant", "smoothing               98.83   +0.10"),
    ("dropout with smoothing, $-0.20$, and the shifts with dropout, $+0.13$", "s04_factorial",
     "dropout x smooth     -0.20  [-0.31, -0.08]  *"),
    ("is $+0.19$ $[+0.07, +0.30]$", "s04_factorial", "dropout              +0.19  [+0.07, +0.30]"),
    ("smoothing is worth 0.77 points and dropout 0.33; the shifts cost 0.13", "s05_add_back",
     "dropout       98.17   +0.33  [+0.03, +0.64]"),
    ("The four gains add up to 1.10", "s05_add_back", "sum of the four gains +1.10"),
    ("dropout adds anything from $-0.17$ to $+0.60$ points, and smoothing from $+0.30$ to $+0.90$",
     "s06_order", "dropout       -0.17    +0.60       +0.21"),
    ("the recipe without shifts is 0.10 points better", "s07_confounded",
     "without shifts, 80 epochs           2800     98.90   -0.10"),
    ("the full recipe reaches 99.10 at a learning rate of 0.005", "s08_retune",
     "full recipe, re-tuned: lr 0.005, 99.10"),
    ("the shifts' from $-0.10$ at equal steps to $+0.30$, the warm-up's from 0.10 to 0.23",
     "s08_retune", "warmup      0.005     98.87   +0.23"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(((98.933 - 98.833) - (98.800 - 98.367)) / 2, 2) == -0.17
    assert round(99.10 - 98.80, 2) == 0.30 and "gained 0.30 points from its own re-tune" in TEX
    assert 16 * 10 == 160 and 2 * 10 == 20 and round(0.115 / 0.26, 2) < 0.5


def test_figure_data():
    loo = (FIG / "loo_addback.csv").read_text().splitlines()
    assert loo[4].startswith("3,smooth,0.433") and len(loo) == 5
    pair = (FIG / "pair.csv").read_text().splitlines()
    assert pair[1] == "0,98.367,98.833" and pair[2] == "1,98.800,98.933"
    order = (FIG / "order.csv").read_text().splitlines()
    assert len(order) == 1 + 96
