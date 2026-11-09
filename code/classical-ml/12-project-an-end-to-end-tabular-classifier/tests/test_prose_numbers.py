"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/12-project-an-end-to-end-tabular-classifier.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("reaches an AUC of 0.958 in ten lines", "s02_naive", "AUC 0.958"),
    ("our honest AUC is 0.597", "s11_one_look", "test AUC 0.597"),
    ("One yes in 7.5 calls overall", "s01_table", "share of yes 0.134"),
    ("and 0.31 in the last two", "s01_table", "0.20 0.31 0.31"),
    ("33\\,979 rows of 40\\,000", "s01_table", "999: 33979"),
    ("an accuracy of 0.939, where saying no to all scores 0.869", "s02_naive", "saying no to all 0.869"),
    ("From 0.958 to 0.706", "s04_pipeline", "AUC 0.706"),
    ("A mean of 851 days, where real values average 15", "s06_sentinel", "mean 851 days, of real values only 15"),
    ("From 0.716 to 0.608", "s07_in_time", "mean 0.608"),
    ("in random folds they add 11 points", "s08_audit", "with them 0.716, without them 0.605"),
    ("fits 0.736 and validates at 0.498", "s09_models", "0.736           0.498"),
    ("its 0.603 is a little flattered", "s09_models", "0.603"),
    ("The best threshold, 0.07", "s10_threshold", "best threshold on validation 0.07"),
    ("from 0.584 to 0.611", "s11_one_look", "[0.584 0.611]"),
    ("The profit is 4\\,649 per thousand rows, and calling everyone would have made 7\\,315",
     "s11_one_look", "calling everyone in these rows: profit 7315"),
    ("gives 0.482", "s12_acceptance", "permuted 0.482, PASS"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
