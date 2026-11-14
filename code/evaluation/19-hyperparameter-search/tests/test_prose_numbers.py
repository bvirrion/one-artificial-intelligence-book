"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/19-hyperparameter-search.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/19-hyperparameter-search"

CLAIMS = [
    ("The method wins by a point, 99.33 against 98.33", "s01_unfair", "gain: +1.00 points"),
    ("falls from 1.00 to 0.67 points on the search's own seed, and to 0.70 on new seeds",
     "s02_fair", "baseline, best of 60: 98.67; gain now +0.67 points"),
    ("and to 0.70 on new seeds", "s02_fair",
     "method - baseline best of 60, 10 new seeds: +0.70 [+0.45, +0.95] points"),
    ("seed 0's two winners tie", "s02_fair",
     "test images, seed 0: method 98.49, baseline best of 60 98.49"),
    ("the method leads by about 0.55 points at every budget", "s03_curve",
     "      60    99.08     98.53   +0.55"),
    ("The best of all 200 settings was found at the sixth", "s04_random",
     "the best of 200 first found at setting 6"),
    ("expected best of 9 settings is 98.09", "s05_halving",
     "random search, 9 settings to the end (243 epochs): expects 98.09"),
    ("Halving spends 243 epochs and picks 98.36 on average; random search needs 621 epochs, 2.6",
     "s05_halving", "after 23 settings, 621 epochs: 2.6 times halving's compute"),
    ("Hyperband spends 357 epochs over 49 settings and picks 98.35", "s06_hyperband",
     "hyperband: 357 epochs a search, picks 98.35 on average over 200 searches"),
    ("Random search needs 22 settings, 594 epochs, to expect as much, 1.7 times", "s06_hyperband",
     "after 22 settings, 594 epochs: 1.7 times hyperband's"),
    ("In 12 searches of 200 the first cut drops the best setting", "s07_liar",
     "best of 81 cut after epoch 1: 12 of 200 searches; warm-up of 100 steps or more: 12"),
    ("picks 98.52 instead of 98.36", "s07_liar",
     "halving from 3 epoch(s): 567 epochs, picks 98.52 on average"),
    ("the search's third setting is the best on new seeds", "s08_seed_in_search",
     "top five: seed 0 98.53, new seeds 98.23; best on new seeds: rank 3"),
    ("for the method's best setting, 0.84 points lower", "s09_selection",
     "method, best               99.33   98.49              -0.84"),
    ("a typical setting scores 1.05 to 1.34 points higher", "s09_selection",
     "baseline, middle ten       96.10   97.15              +1.05"),
    ("a typical setting gains 1.34", "s09_selection",
     "method, middle ten         96.17   97.51              +1.34"),
    ("leads by 0.20 points with an interval from $-0.03$ to $+0.43$", "s10_report",
     "difference +0.20 [-0.03, +0.43]"),
    ("found 99.33, a quarter of a point above its curve's 99.08", "s03_curve",
     "      60    99.08"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 194 * 27 == 5238 and "5\\,238 epochs" in TEX
    assert 27 + 12 + 6 + 4 == 49
    assert round(55.12 - 32.39) == 23 and round(94.67 - 90.95, 1) == 3.7
    assert round(567 / 243, 1) == 2.3 and round(98.53 - 98.23, 2) == 0.30
    assert round(-0.84 - 1.34, 1) == -2.2 and "about two points of selection" in TEX


def test_figure_data():
    curve = (FIG / "curve.csv").read_text().splitlines()
    assert len(curve) == 201 and curve[60].startswith("60,99.075")
    halv = (FIG / "halving.csv").read_text().splitlines()
    assert "243,98.362,halving eta 3" in halv and "357,98.352,Hyperband" in halv
    warm = (FIG / "warmup.csv").read_text().splitlines()
    assert warm[1].startswith("1,55.116") and warm[4].split(",")[3].startswith("94.67")
