"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/17-policy-optimisation-at-scale.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/17-policy-optimisation-at-scale"

CLAIMS = [
    ("the gradient's noise is 4.3 times its signal with nothing subtracted and 5.8 times with the group's mean",
     "s02_baselines", "none        2.8   4.3   5.4"),
    ("5.8 times with the group's mean", "s02_baselines", "group       4.3   5.8   7.9"),
    ("and 8.7 against 22.3 fifty updates later", "s02_baselines", "none        6.9   8.7  18.3"),
    ("and 8.7 against 22.3 fifty updates later", "s02_baselines", "group      10.0  22.3  27.7"),
    ("gradients of norm 6.6 and 3.8 whose cosine is 0.215", "s01_variance", "cosine of the two: 0.215"),
    ("gradients of norm 6.6 and 3.8", "s01_variance", "batch 1: reward 0.78125, gradient norm 6.6"),
    ("the variance is 29.37 and the squared norm of the mean 5.41: noise to signal 5.4", "s01_variance",
     "200 batches: variance 29.37"),
    ("4.2 with the batch's mean", "s02_baselines", "batch       3.1   4.2   7.3"),
    ("4.0 with the learned value", "s02_baselines", "value       3.5   4.0   7.6"),
    ("8.7 with none against 19.0 to 22.5 with every baseline", "s02_baselines", "value      10.1  19.0  29.9"),
    ("8.7 with none against 19.0 to 22.5 with every baseline", "s02_baselines", "group_std  10.2  22.5  28.2"),
    ("Right replies have squared gradient norms of 1\\,170 (worked) and 1\\,380 (direct)", "s03_why",
     "right, worked: 100 replies, squared gradient norm   1170"),
    ("wrong ones 6\\,224 (direct) and 30\\,152 (worked, 6 replies)", "s03_why",
     "wrong, worked:   6 replies, squared gradient norm  30152"),
    ("The mean reward is 0.719, and the constant baseline of least variance is 0.282", "s03_why",
     "mean reward 0.719; constant baseline of least variance 0.282"),
    ("the medians are 0.99 with no baseline, 0.96 with the batch's mean, 0.95 with the group's and 0.95 with the "
     "learned value", "s04_runs", "none       0.81 0.94 0.95   0.93 0.99 0.99"),
    ("0.81 to 0.96, 0.87 to 0.97 and 0.88 to 0.96", "s04_runs", "batch      0.81 0.92 0.94   0.81 0.96 0.96"),
    ("0.81 to 0.96, 0.87 to 0.97 and 0.88 to 0.96", "s04_runs", "value      0.80 0.90 0.95   0.88 0.95 0.96"),
    ("the medians are 0.95, 0.95, 0.94, 0.91 and 0.88", "s05_group_size",
     " 32   2   0.71 0.81 0.86   0.69 0.88 0.94   0.02 0.06 0.14     0.24 0.30 0.46"),
    ("0.74 early and 0.89 late at $K = 2$", "s05_group_size",
     "  2  32   0.76 0.90 0.92   0.86 0.95 0.97   0.74 0.74 0.83     0.88 0.89 0.94"),
    ("the lowest seeds fall to 0.74 and 0.69", "s05_group_size", " 16   4   0.65 0.86 0.92   0.74 0.91 0.96"),
    ("In the first batch 4 of 16 groups have equal rewards", "s06_nan",
     "update 1: 4 of 16 groups equal; rewards [1, 1, 1, 1] -> advantages [nan, nan, nan, nan]"),
    ("every one of the 105\\,728 parameters becomes NaN", "s06_nan", "NaN parameters: 105728"),
    ("and at updates 7, 1 and 6 with $K = 16$", "s07_std", "first NaN at updates [7, 1, 6]"),
    ("every seed is NaN at the first update with $K = 4$", "s07_std", "first NaN at updates [1, 1, 1]"),
    ("scores 0.88 and 0.95 at the median after 50 and 200 updates, against 0.91 and 0.95", "s07_std",
     "divided by std + 1e-6                   0.81 0.88 0.95   0.85 0.95 0.95"),
    ("Noise to signal 4.2 to 8.1 against 4.3 to 7.9", "s08_swapped", "swapped  noise to signal [4.2, 5.2, 8.1]"),
    ("scores after 200 updates 0.86 to 0.97 against 0.87 to 0.97", "s08_swapped",
     "score at 200 [0.8575, 0.9475, 0.965]"),
    ("The reward climbs from 0.869 to 0.972 while the held-out score stays between 0.943 and 0.965", "s09_dashboard",
     "161-200   0.972   0.91          3.01           1.22       26.0     0.955"),
    ("rises from 0.68 to 0.91, the gradient norm falls from 4.73 to 3.01", "s09_dashboard",
     "  1- 40   0.869   0.68          4.73           0.61       20.7     0.943"),
    ("the score after 200 updates is 0.96 to 0.99 against 0.87 to 0.97", "s10_dynamic",
     "dynamic sampling: score at 200 0.96 0.98 0.99; samples drawn [73536, 86592, 95936]"),
    ("for 3.4 to 12.3 useful groups", "s10_dynamic", "groups trained on per update, 151-200: 3.36 5.94 12.28"),
    ("Once it has drawn 12\\,800 samples its score is 0.90 to 0.97", "s10_dynamic",
     "score once it has drawn 12,800 samples: 0.90 0.95 0.97"),
    ("The three rules end at 0.95, 0.95 and 0.93 at the median", "s11_length",
     "token               0.88 0.93 0.97   0.95 0.98 1.00     0.99 1.00 1.00"),
    ("0.95 at the median with one step, 0.82 with four clipped, 0.21 with four unclipped (one seed at 0.01), and 0.96",
     "s12_epochs", "4 steps, unclipped     0.32 0.41 0.55   0.01 0.21 0.60   31.37 45.91 57.51"),
    ("The KL per update is 1.26, 11.25, 45.91 and 1.85 thousandths", "s12_epochs",
     "4 steps, clipped, lr/4 0.77 0.89 0.94   0.91 0.96 0.96   1.57 1.85 2.35"),
    ("The KL per update is 1.26, 11.25", "s12_epochs", "4 steps, clipped       0.68 0.79 0.80   0.70 0.82 0.89   10.44 11.25"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    variance = {r["baseline"]: r for r in _rows("variance")}
    assert variance["none"]["seed"] == "4.3266" and variance["group"]["mid"] == "22.2651"
    sizes = {r["k"]: r for r in _rows("group_size")}
    assert sizes["32"]["at200"] == "0.8800" and sizes["4"]["at200"] == "0.9550"
    zero = _rows("zero")
    assert len(zero) == 20 and zero[8]["draws"] == "8.0000" and zero[-1]["zero"] == "0.8688"
