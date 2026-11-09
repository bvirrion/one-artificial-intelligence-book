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
FIG = ROOT / "figdata" / "classical-ml" / HERE.name

CLAIMS = [
    ("a logistic regression reads 76 percent", "s03_threshold", "no self-training: test accuracy 0.757"),
    ("70 percent sure of, and retrain: 81 percent", "s03_threshold", "     0.70                              1409            0.841           0.813"),
    ("it falls to 66 percent", "s03_threshold", "     0.95                               314            0.902           0.657"),
    ("about 98 labels drawn at random and 70 chosen well", "s12_labels_needed", "random              97.5"),
    ("about 98 labels drawn at random and 70 chosen well", "s12_labels_needed", "margin              70.0"),
    ("One label per digit gives 0.640; two give 0.757; ten give 0.912; the whole pool of 1\\,500 gives 0.966",
     "s01_curve", "  1500                                0.966"),
    ("ten give 0.912", "s01_curve", "   100                                0.912"),
    ("The first round adds 533 rows, 97.4 percent of them right; by round five 1\\,411 rows, 84.6 percent right",
     "s02_self_training", "    1             533            0.974           0.798             0.842"),
    ("Test accuracy climbs from 0.754 to 0.845, and the mean confidence from 0.593 to 0.946", "s02_self_training",
     "    5            1411            0.846           0.845             0.946"),
    ("Thresholds 0.5 and 0.7 raise it to 0.796 and 0.813", "s03_threshold", "0.798           0.796"),
    ("lower it to 0.721 and 0.657, although their pseudo-labels are the most accurate, 0.888 and 0.902", "s03_threshold",
     "     0.90                              1004            0.888           0.721"),
    ("Five rounds add 378 rows, 95 percent right", "s05_confirmation", "    5     378   0.952           0.680        0.707"),
    ("test digits wrongly called 0, 2 or 4 go from 12 to 69", "s05_confirmation", "12 before, 69 after"),
    ("Labels only: 0.754, worst draw 0.690. With the consistency term: 0.788, worst draw 0.731", "s06_consistency",
     "with consistency, w=1: mean 0.788, sd 0.037, worst 0.731"),
    ("Labels only: 0.754, worst draw 0.690", "s06_consistency", "labels only          : mean 0.754, sd 0.043, worst 0.690"),
    ("Digits 0 to 4: nearest neighbour on the labels alone 0.799; propagated, 0.761 with 100 unlabelled rows, 0.803"
     " with 300 and 0.839 with 1\\,480", "s04_assumption",
     "100 unlabelled 0.761, 300 unlabelled 0.803, 1480 unlabelled 0.839"),
    ("Ink: logistic regression 0.693, nearest neighbour 0.548; propagated, 0.515, 0.496 and 0.493", "s04_assumption",
     "100 unlabelled 0.515, 300 unlabelled 0.496, 1480 unlabelled 0.493"),
    ("Ink: logistic regression 0.693, nearest neighbour 0.548", "s04_assumption", "logistic 0.693, 1-NN 0.548"),
    ("Tuned on 200 extra labels: 0.815. Tuned on 10: 0.771, and seven of the ten draws pick threshold 0",
     "s07_big_validation", "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.7, 0.9]"),
    ("Logistic regression on all 220 labels: 0.937", "s07_big_validation", "test accuracy 0.937"),
    ("0.928 against 0.892 at 100 labels, 0.943 against 0.922 at 150", "s08_active",
     "least confident  mean    0.437    0.623    0.786    0.859    0.928    0.943"),
    ("Margin leads at every size: 0.856 against 0.789 for random at 40 labels, 0.954 against 0.922 at 150",
     "s09_strategies", "margin     mean   0.437   0.691   0.856   0.891   0.927   0.954"),
    ("Entropy trails random up to 60 labels and passes it by 100", "s09_strategies",
     "entropy    mean   0.437   0.588   0.704   0.826   0.909   0.947"),
    ("The top-20 batches hold 2 distinct images each, and at 170 labels reach 0.762, against 0.922 at random",
     "s10_batch", "top k            0.474  0.585  0.664  0.762   2.0"),
    ("Skipping near rows gives 20 distinct images per batch and 0.956", "s10_batch", "0.956   20.0"),
    ("On random labels, cross-validation says 0.920 and the test rows say 0.922. On margin labels, cross-validation"
     " says 0.657 and the test rows 0.954", "s11_biased_estimate", "margin  labels: cross-validated 0.657, test 0.954"),
    ("Random needs a median of 97.5 labels, between 70 and 155; margin 70, between 55 and 80", "s12_labels_needed",
     "margin              70.0        55        80"),
    ("the committee 75, least confidence 80, entropy 90", "s12_labels_needed", "committee           75.0"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(name):
    lines = (FIG / name).read_text(encoding="utf8").split()
    return [[float(v) for v in line.split(",")] for line in lines[1:]]


def test_figure_captions():
    m = {int(r[0]): r for r in rows("methods.csv")}
    assert round(m[20][2] - m[20][1], 2) == 0.07 and m[200][2] - m[200][1] < 0.01
    assert round(m[20][4] - m[20][3], 2) == 0.04 and round(m[200][4] - m[200][3], 1) == 0.0
    t = {int(r[0]): r for r in rows("rounds_test.csv")}
    assert (round(t[0][1], 3), round(t[5][1], 3), round(t[5][2], 3)) == (0.757, 0.813, 0.657)
    p = rows("rounds_pseudo.csv")
    assert all(r[2] > r[1] for r in p)
    a = {int(r[0]): r for r in rows("active.csv")}
    assert all(a[n][3] > a[n][1] for n in a if n >= 15)
    assert round(max(a[n][3] - a[n][1] for n in a), 2) == 0.07
    assert max(n for n in a if a[n][1] + a[n][2] >= a[n][3] - a[n][4] and n < 115) == 75
    assert "the one-standard-deviation bands overlap up to about 75 labels" in TEX
    xm, xp = [r[0] for r in rows("chosen_margin.csv")], [r[0] for r in rows("pool.csv")]
    assert tuple(round(x, 2) for x in (min(xm), max(xm), min(xp), max(xp))) == (-1.15, 1.1, -1.96, 1.83)
    assert "between $-1.15$ and $1.1$ where the pool runs from $-1.96$ to $1.83$" in TEX
