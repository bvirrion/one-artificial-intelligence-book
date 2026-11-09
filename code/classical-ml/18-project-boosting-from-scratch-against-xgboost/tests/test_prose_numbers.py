"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("It passes, with 0.9141 against 0.9118", "s06_acceptance", "test AUC: ours 0.9141, XGBoost 0.9118"),
    ("the library is about ten times faster", "s06_acceptance", "ratio 10"),
    ("37 percent good, 303 values missing", "s01_binner", "share good 0.371, missing 303"),
    ("The binner crashes on the first missing value", "s01_binner", "OverflowError: Python integer 256 out of bounds for uint8"),
    ("Values in bins 0 to 254 and missing values in bin 255", "s02_binner_fixed",
     "missing values in bin 255, the others in bins 0 to 254"),
    ("cuts the alcohol column, 10, at bin 135 of 255", "s03_tree", "(10, 135, False)"),
    ("0.9141 and 0.9138", "s04_forest", "scikit-learn forest: test AUC 0.9138"),
    ("falls from 0.584 after one round to 0.221 after 100", "s05_booster", "[0.5837, 0.3587, 0.2708, 0.2206]"),
    ("the margins correlate at 0.984", "s06_acceptance", "correlation of margins 0.9844"),
    ("0.507 after 10 rounds against 0.359", "s07_wrong_hessian", "after 10 and 100 rounds 0.5071, 0.3273"),
    ("The scores are close, 0.9142 against 0.9148", "s08_search", "random: 16 settings, best CV AUC 0.9148"),
    ("random search tried 16 of each continuous knob and 5 depths", "s08_search",
     "max_depth 5, learning_rate 16, reg_lambda 16, subsample 16"),
    ("The folds stop at 93, 101 and 90 rounds", "s09_stop_in_folds", "[93, 101, 90]"),
    ("The untouched test AUC is 0.9223", "s09_stop_in_folds", "untouched test AUC 0.9223"),
    ("Alcohol pushes row 7 up by 1.37, sulphates down by 0.45", "s10_shapley",
     "Shapley values: +1.3652, +0.1074, -0.4520, +0.0000"),
    ("agree to $3 \\times 10^{-7}$", "s12_treeshap", "200 rows: 2.7e-07"),
    ("with 31 percent of the attribution, and the test AUC jumps from 0.912 to 0.973", "s13_leak",
     "note 0.31, alcohol 0.24"),
    ("alcohol's 35 percent splits into 26 and 9", "s14_duplicate", "alcohol 0.26, its copy 0.09, together 0.35"),
    ("moves the probability by 0.163 instead of 0.221", "s14_duplicate", "mean change in probability +0.163"),
    ("The trees win, 0.922 against 0.887", "s15_network", "network        test AUC 0.8867"),
    ("Rotation costs the trees 0.011", "s16_rotate_and_noise", "rotated                  0.8944"),
    ("On pixels the network is ahead, 0.978 against 0.970", "s17_digits", "3 seeds: 0.9782 (0.9765-0.9799)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_differences_quoted():
    assert round(0.9216 - 0.9105, 3) == 0.011 and round(0.8929 - 0.8705, 3) == 0.022
    assert round(0.9223 - 0.9118, 4) == 0.0105
