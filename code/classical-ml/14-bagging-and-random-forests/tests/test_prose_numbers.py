"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/14-bagging-and-random-forests.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("scores 0.748 on held-out rows", "s01_one_tree", "test 0.748"),
    ("0.752 on average, no better than the first", "s03_bagging", "mean 0.752"),
    ("Voting together, they score 0.847", "s03_bagging", " 100 trees voting: test 0.847"),
    ("a hundred members leave 0.305 of the variance", "s04_correlated", "0.3      100    0.3053"),
    ("from 0.822 at one column to 0.848 at eight", "s05_max_features", "8      0.748        0.284   0.848"),
    ("Out of bag, 0.845; on the test rows, 0.845", "s06_oob", "test       0.845"),
    ("Out of bag, 0.642. On new batches, 0.524", "s07_grouped_oob", "forty new batches     0.524"),
    ("A cross-validation by batch gives 0.490", "s07_grouped_oob", "5-fold by batch       0.490"),
    ("The continuous noise column scores 0.158", "s08_impurity_importance", "noise, continuous  0.158"),
    ("The coin with a signal costs 0.031 when shuffled", "s09_permutation", "coin with signal    0.031"),
    ("0.243 and 0.244", "s10_twin", "its copy, impurity 0.244"),
    ("falls from 0.169 to 0.054 and 0.060", "s10_twin", "permutation 0.060"),
    ("0.697 against 0.695", "s11_stumps", "one stump      test 0.695"),
    ("they reach 0.755", "s11_stumps", "4 columns tried: test 0.755"),
    ("the forest predicts 20.7", "s12_beyond", "   30    60.0    20.7  60.1      0.80"),
    ("Bounds of 0.89 to 1.10", "s14_strength", "1.10         0.178"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
