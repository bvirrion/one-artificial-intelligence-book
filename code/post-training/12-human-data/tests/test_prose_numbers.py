"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/12-human-data.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/12-human-data"

CLAIMS = [
    ("Agreement runs from 0.78 for the two best raters to 0.61 for the two worst, 0.675 on average", "s01_panel",
     "mean of the 10 pairs: 0.675"),
    ("from 0.78 for the two best raters", "s01_panel", "rater 0     1.00   0.78"),
    ("to 0.61 for the two worst", "s01_panel", "rater 3     0.69   0.66   0.65   1.00   0.61"),
    ("against 0.500 by chance: kappa 0.700", "s02_kappa", "observed 0.85, chance 0.500, kappa 0.700"),
    ("Raters 0 and 1 agree on 0.775, kappa 0.550", "s02_kappa", "agreement 0.775, kappa 0.550"),
    ("two careful raters agree on 0.936, kappa 0.472", "s02_kappa", "careful vs careful  agreement 0.936  kappa 0.472"),
    ("a careful and a lazy rater agree on 0.929, kappa 0.000", "s02_kappa", "agreement 0.929  kappa 0.000"),
    ("The shorter reply is the right one on 0.260 of pairs", "s03_misread",
     "pairs where the shorter reply is the right one: 0.260"),
    ("panel B agrees on 0.914 and its majority is right on 0.260", "s03_misread",
     "B: reads it as shorter       0.914            0.260"),
    ("Panel A agrees on 0.675 and its majority is right on 0.946", "s03_misread",
     "A: reads it as meant         0.675            0.946"),
    ("make a majority right 0.846 of the time, the binomial 0.837; at 0.9, 0.993", "s04_majority",
     "0.7        0.703           0.846      0.837"),
    ("make a majority right 0.846 of the time, the binomial 0.837; at 0.9, 0.993", "s04_majority",
     "0.9        0.894           0.993"),
    ("five raters at 0.55 give 0.61", "s04_majority", "0.55       0.549           0.606"),
    ("The unequal panel's majority, 0.946, beats its best rater, 0.897, and is wrong on 0.035", "s04_majority",
     "best rater 0.897, majority 0.946"),
    ("is wrong on 0.035 of items", "s04_majority", "the majority wrong: 0.035"),
    ("right on 0.9500 of items, against 0.9455 for the majority; the two differ on 57 items", "s05_em",
     "labels right: majority 0.9455, Dawid-Skene 0.9500"),
    ("the two differ on 57 items", "s05_em", "items on which they differ: 57"),
    ("2\\,000, 2\\,000, 1\\,808, 2\\,000 and 2\\,000 labels long", "s06_skipped",
     "labels delivered per rater: [2000, 2000, 1808, 2000, 2000]"),
    ("EM estimates rater~2 at 0.801 from its 1\\,808 labels", "s06_skipped", "    2      1808          0.803      0.801"),
    ("EM's labels are right on 0.945, the majority's on 0.922", "s07_spam", "0.74/0.74  0.51/0.50     0.922        0.945"),
    ("both 0.61, are estimated at 0.66, and EM keeps 0.930 against the majority's 0.847", "s07_spam",
     "0.61/0.66  0.61/0.66     0.847        0.930"),
    ("its labels are right on 0.036, sure of 0.685 of items", "s07_spam", "0.16/0.84     0.389        0.036"),
    ("its labels are right on 0.036, sure of 0.685 of items", "s07_spam", "99 % sure of: 0.685"),
    ("right on 0.389 of items", "s07_spam", "0.389"),
    ("The spammer scores 0.50 on the gold questions", "s08_gold", "gold accuracy:  [0.92 0.84 0.79 0.76 0.5 ]"),
    ("The inverted panel's EM labels are right on 0.03 of them; flipped, they are right on 0.964", "s08_gold",
     "right on 0.03 of gold questions; after the check, on 0.964 of all items"),
    ("The drifter scores 0.74 over the batch", "s08_gold", "(whole batch 0.74)"),
    ("0.52 to 0.68 after", "s08_gold", "items 1200-1599: 0.52"),
    ("0.52 to 0.68 after", "s08_gold", "items 1000-1399: 0.68"),
    ("0.85 to 0.94 in every window before item 1\\,200", "s08_gold", "items    0- 399: 0.94"),
    ("0.85 to 0.94 in every window before item 1\\,200", "s08_gold", "items  600- 999: 0.85"),
    ("Agreement is 0.677 under version~1 and 0.672 under version~2", "s09_version", "      2      0.672"),
    ("from 0.265 to 0.793, a $z$-score of 48.3", "s09_version", "z = 48.3"),
    ("from right on 0.953 to right on 0.278", "s09_version", "      2      0.672              0.793   (0.278)"),
    ("a held-out accuracy of 0.928 to 0.946 and a best-of-8 gold of 0.87 to 0.90, against 0.62", "s10_downstream",
     "truth              1.000   0.928  0.946  0.942                 0.87   0.90   0.90"),
    ("against 0.62 for one sampled reply", "s10_downstream", "no reward model: 0.62"),
    ("The single rater gives 0.814 to 0.870 and 0.69 to 0.76", "s10_downstream",
     "single             0.750   0.814  0.870  0.848                 0.69   0.74   0.76"),
    ("the majority and Dawid--Skene, 0.898 to 0.938 and 0.82 to 0.91", "s10_downstream",
     "majority           0.945   0.916  0.938  0.898                 0.87   0.91   0.82"),
    ("the majority and Dawid--Skene, 0.898 to 0.938 and 0.82 to 0.91", "s10_downstream",
     "ds                 0.950   0.912  0.938  0.936                 0.88   0.89   0.86"),
    ("The misread labels give 0.164 to 0.228 and 0.17 to 0.26", "s10_downstream",
     "misread            0.260   0.228  0.164  0.228                 0.26   0.17   0.22"),
    ("labels right 0.689 give a held-out accuracy of 0.816 to 0.856", "s11_noise_bias",
     "pocket      noise30         0.689   0.816  0.856  0.832        0.74   0.71   0.74"),
    ("labels right 0.905, wrong on fixed sums, give 0.810 to 0.826", "s11_noise_bias",
     "pocket      bias10          0.905   0.810  0.826  0.820        0.78   0.77   0.76"),
    ("In the principles world, 0.796 to 0.829 against 0.802 to 0.861", "s11_noise_bias",
     "principles  noise30         0.690   0.827  0.796  0.829        0.68   0.65   0.61"),
    ("In the principles world, 0.796 to 0.829 against 0.802 to 0.861", "s11_noise_bias",
     "principles  bias10          0.900   0.802  0.813  0.861        0.71   0.71   0.69"),
    ("With crowd labels only, 0.746 to 0.771 of labels are right, 0.580 on the hard items", "s12_expert",
     "         0.0  -           0.746  0.771  0.766    0.580   0.928"),
    ("from 0.928 to 0.849 at 0.7", "s12_expert", "         0.7  hard        0.793  0.800  0.797    0.739   0.849"),
    ("The misread batch has the best agreement, 0.91, and kappa, 0.83", "s13_dashboard",
     "misread guideline       0.91   0.83     0.96         0.28      0.27     0.95     0.260"),
    ("The spammer shows as a worst rater at 0.50 on gold", "s13_dashboard", "a spammer               0.62   0.25     0.76         0.50"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def test_figure_data_matches_outputs():
    pocket, principles = _rows("pocket"), _rows("principles")
    assert pocket["noise30"]["rm_mid"] == "0.8320" and pocket["bias10"]["rm_mid"] == "0.8200"
    assert pocket["misread"]["right"] == "0.2595" and pocket["truth"]["bo8_mid"] == "0.8967"
    assert principles["bias10"]["rm_hi"] == "0.8612" and principles["noise30"]["right"] == "0.6898"


def test_derived_numbers():
    assert round(0.9 * 0.85 + 0.1 * 0.15, 2) == 0.78 and round(0.606 - 0.549, 2) == 0.06
    assert round(0.950 - 0.945, 3) == 0.005 and "0.005 by which Dawid--Skene's labels beat the majority's" in TEX
    assert round(0.942 - 0.848, 1) == 0.1 and round(0.90 - 0.74, 2) == 0.16
    assert "One rater costs about 0.1 of held-out accuracy and 0.16 of best-of-8 gold at the median" in TEX
    assert round(0.90 - 0.77, 2) == 0.13 and round(0.78 - 0.71, 2) == 0.07 and round(0.78 - 0.65, 2) == 0.13
    assert "the bias costs 0.13 of gold in the pocket world and 0.07 in the principles world, against 0.16 and 0.13" in TEX
    gold = [(0.13 / (1 - 0.905)) / (0.16 / (1 - 0.689)), (0.07 / (1 - 0.900)) / (0.13 / (1 - 0.690))]
    assert [round(g, 1) for g in gold] == [2.7, 1.7] and "about 1.7 and 2.7 times as much gold" in TEX
    held = [((0.942 - 0.820) / (1 - 0.905)) / ((0.942 - 0.832) / (1 - 0.689)),
            ((0.924 - 0.813) / (1 - 0.900)) / ((0.924 - 0.827) / (1 - 0.690))]
    assert [round(h, 1) for h in held] == [3.6, 3.5] and "about 3.6 and 3.5 times as much held-out accuracy" in TEX
    assert round(0.797 - 0.766, 2) == 0.03 and 0.774 - 0.766 <= 0.01
