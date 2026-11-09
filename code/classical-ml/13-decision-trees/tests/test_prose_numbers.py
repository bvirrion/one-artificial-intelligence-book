"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/13-decision-trees.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("it scores 1.000 again, with 65 leaves", "s07_shuffled", "leaves 65, train 1.000"),
    ("scores 1.000 on them and 0.819 on the other 72", "s04_predict", "leaves 7  train 1.000  test 0.819"),
    ("the first question is about proline", "s02_split", "proline <= 755.000"),
    ("Python's limit of 1\\,000 nested calls", "s05_no_stop", "recursion limit of this Python: 1000"),
    ("grow fine, seven levels deep", "s05_no_stop", "deepest leaf at depth 7"),
    ("with the two copies alone in the deepest call", "s05_no_stop", "holding 2 rows"),
    ("Two questions give the best test score, 0.934", "s06_depth", "2           4  0.950  0.934"),
    ("and stops growing: 14 leaves", "s06_depth", "6          14  1.000  0.930"),
    ("below the 0.623 of always saying benign", "s07_shuffled", "test 0.500, majority share 0.623"),
    ("The customer number gains 0.953 bits", "s08_row_id", "customer id          0.953"),
    ("against 0.637 for the best measurement", "s08_row_id", "mean concave points  0.637"),
    ("the score of a constant", "s08_row_id", "train 1.000, test 0.627, unseen values 1.000"),
    ("Thirteen different shapes", "s10_unstable", "different first three levels: 13"),
    ("changes 3.5 percent of them", "s10_unstable", "worst 0.035"),
    ("from 0.908 to 0.952", "s10_unstable", "from 0.908 to 0.952"),
    ("The full tree has 43 leaves", "s11_prune", " 0.0000     43  1.000  0.807"),
    ("scores 0.921, against 0.833 unpruned", "s11_prune", "8 leaves, test 0.921; unpruned test 0.833"),
    ("At 45 degrees, 37 leaves for the same line, and 0.975", "s12_rotated", "   45      37  0.975"),
    ("and 0.972 and 0.965 of test predictions in common", "s13_sklearn", "ours and sklearn 0.965"),
    ("0.5000 on the wines, 0.4444 on the tumours", "s13_sklearn", "Gini gain ours 0.4444, sklearn 0.4444"),
    ("visits 38 times as many rows", "s14_cost", "115,726    38.2  True"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
