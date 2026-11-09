"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/17-lightgbm-and-catboost.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("reach a test AUC of 0.876", "s10_greedy_ts", "five real columns            0.981     0.876"),
    ("Training AUC goes up to 0.998, and test AUC falls to 0.650", "s10_greedy_ts",
     "plus the ID's mean label     0.998     0.650"),
    ("and it scores 0.879, as if", "s13_catboost", "boosting_type Ordered                              0.916     0.879"),
    ("about a sixth of the gain on the mean radius", "s01_histogram", "      4 bins: gain 259.89 at 15.78"),
    ("and a fifth on the worst concave points", "s01_histogram", "      4 bins: gain 282.31 at 0.1614"),
    ("Building both children from their rows reads 2\\,091 rows; building only the smaller child reads 291",
     "s02_subtraction", "naive 2091, with subtraction 291"),
    ("Twelve splits.", "s02_subtraction", "12 of 12"),
    ("a model that predicts 0.6333 for every row", "s03_tiny", "distinct predictions on all 569 rows: 1, value 0.6333"),
    ("(\\emph{used features: 0})", "s03_tiny", "number of used features: 0"),
    ("the test AUC is the worst of the five, 0.840", "s04_leaf_wise", "       255         -1                 1            23     0.840"),
    ("Restoring the minimum of 20 brings it to 0.856, and a depth limit of 8 to 0.861", "s04_leaf_wise",
     "       255          8                20             8     0.861"),
    ("still grows trees 25 deep on 1\\,000 rows", "s04_leaf_wise",
     "        31         -1                20            25     0.857"),
    ("the top tenth of rows holds 62 percent of $|g|$", "s05_goss", "the top tenth of rows holds 0.62 of |g|"),
    ("the GOSS estimate is three times less spread", "s05_goss", "spread 2.59e-06"),
    ("GOSS is slower at both sizes, by 21 and 14 percent", "s06_goss_library",
     " 20000       goss             0.94"),
    ("from 5\\,000 rows read instead of 200\\,000", "s07_bundling", "200000 column by column, 5000 for the bundle"),
    ("The 40 one-hot columns become one bundle", "s07_bundling", "43 columns -> 4 bundles; sizes [40, 1, 1, 1]"),
    ("The library refuses the object column and names it", "s08_strings", "Fields with bad pandas dtypes: city: object"),
    ("Integer codes need many cuts", "s09_categories", "integer codes          2                    0.672"),
    ("test AUC 0.863 to 0.879", "s11_other_ts", "hold-out                   0.998     0.863"),
    ("0.51617 against 0.51651", "s11_other_ts", "label 1 rows get at most 0.51617, label 0 rows at least 0.51651"),
    ("its training AUC is 1.000", "s11_other_ts", "five columns plus that one  1.000     0.500"),
    ("gets the prior, 0.6", "s12_ordered_ts", "row 4: label 0, statistic 0.600"),
    ("$(1 + 1 \\times 0.6)/(2 + 1) = 0.533$", "s12_ordered_ts", "row 1: label 0, statistic 0.533"),
    ("On the ID column, test AUC 0.878", "s12_ordered_ts", "train AUC 0.984, test AUC 0.878"),
    ("test AUC 0.879 and 0.884, against 0.885 without it", "s13_catboost", "no ID column"),
    ("Four questions and sixteen leaves per tree", "s14_oblivious", "50 trees; questions per tree [4]; leaves per tree [16]"),
    ("A prediction is 200 comparisons", "s14_oblivious", "comparisons per row: 200"),
    ("it is 20 to 180 times slower", "s15_three_libraries", "breast cancer         CatBoost  0.9877 and 0.9911              7.33"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_ratios_quoted():
    assert round(0.94 / 0.78 - 1, 2) == 0.21 and round(2.87 / 2.51 - 1, 2) == 0.14
    assert round(6.43 / 0.32) == 20 and round(7.33 / 0.04) == 183
    assert round(2.59e-06 / 8.63e-06, 1) == 0.3
