"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/16-xgboost.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("read one leaf: 0.565217435", "s04_one_tree", "3:leaf=0.565217435,cover=50.75"),
    ("$0.3 \\times 97.5 / 51.75 = 0.565217$", "s04_one_tree", "leaf 0.565217  (cover 50.75)"),
    ("$\\lambda = 1$ shrinks it to a third", "s02_leaf_weight", "lambda  1.0: one leaf for all eight rows, w = 0.3333"),
    ("The best cut is at 4.5, with 2.1667", "s03_gain", "   4.5        4      1.0   1.00   -2.0   1.00   2.1667"),
    ("85.25 is $341 \\times \\frac14$", "s04_one_tree", "gain=225.781845,cover=85.25"),
    ("agree to $2.4 \\times 10^{-6}$", "s05_rounds", "    50                        2.4e-06     3.5e-01"),
    ("the same gain, 2.8925", "s05_rounds", "gain=2.89248276"),
    ("An accuracy of 0.821", "s06_margins", "accuracy at 0.5: 0.821, AUC 0.910"),
    ("177 decisions out of 2\\,000 moved, and the right threshold gives 0.840", "s06_margins", "decisions that differ: 177 of 2000"),
    ("A margin of 0.5 is a probability of 0.622", "s06_margins", "a score of 0.5 is a probability of 0.622"),
    ("here 84 percent do not", "s06_margins", "outside [0, 1]: 84%"),
    ("stops growing at 817 leaves", "s07_knobs", "gamma 1                                 817"),
    ("at a test accuracy of 0.925 against 0.956", "s08_min_child", "test accuracy 0.956"),
    ("would need 235 of them", "s08_min_child", "needs 235 of them"),
    ("Sending them left gains 133.44; right, 99.25", "s09_missing", "missing rows go right  gain 99.2514"),
    ("The 88 missing rows are 61 percent benign", "s09_missing", "the missing rows: 88, share benign 0.614"),
    ("throws the information away: 0.6611", "s10_informative_missing", "random draws   test log-loss 0.6611"),
    ("Training stopped after 43 trees with the best at iteration 22", "s13_early_stopping", "best iteration 22, trees kept in the model 43"),
    ("The AUC hardly moves, 0.887 and 0.885", "s14_scale_pos_weight", "            16.9  0.885          0.124"),
    ("from 0.047 to 0.124", "s14_scale_pos_weight", "             1.0  0.887          0.047"),
    ("the first cover in \\cref{lst:cml:xgboost:minchild} is 79.70", "s08_min_child", "    1       3                  79.70"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
