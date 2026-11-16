"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/12-fairness-and-governance.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/12-fairness-and-governance"

CLAIMS = [
    ("blocks 1.39\\,\\% of the orders from one region of the shop and 1.92\\,\\% of the orders from the other",
     "s01_groups", "A        50,358      1.81%      0.0186       1.39%"),
    ("1.92\\,\\% of the orders from the other", "s01_groups", "B        33,684      2.36%      0.0231       1.92%"),
    ("A threshold of 0.28. Region A has 50\\,358 orders and 1.81\\,\\% of them are fraud; region B has 33\\,684 and "
     "2.36\\,\\%", "s01_groups", "threshold 0.28, chosen on days 180-269"),
    ("Region A: FPR 0.0031 [0.0026, 0.0036], TPR 0.5985 [0.5699, 0.6315], precision 0.7783", "s02_disaggregate",
     "  TPR             0.5985  [0.5699, 0.6315]"),
    ("FPR 0.0031 [0.0026, 0.0036]", "s02_disaggregate", "  FPR             0.0031  [0.0026, 0.0036]"),
    ("precision 0.7783", "s02_disaggregate", "  precision       0.7783"),
    ("Region B: FPR 0.0030 [0.0025, 0.0036], TPR 0.6884 [0.6560, 0.7189], precision 0.8457", "s02_disaggregate",
     "  TPR             0.6884  [0.6560, 0.7189]"),
    ("FPR 0.0030 [0.0025, 0.0036]", "s02_disaggregate", "  FPR             0.0030  [0.0025, 0.0036]"),
    ("precision 0.8457", "s02_disaggregate", "  precision       0.8457"),
    ("within a tenth of a point of the fraud rate", "s02_disaggregate", "  score - rate   -0.0006"),
    ("A fraud is caught 59.9\\,\\% of the time in A and 68.8\\,\\% in B", "s02_disaggregate", "0.5985"),
    ("a block is right 77.8\\,\\% of the time in A and 84.6\\,\\% in B", "s03_parity",
     "  A           1.39%   0.31%   59.8%      77.8%"),
    ("One threshold: cost \\$761 per 1\\,000 orders", "s03_parity", "one threshold, 0.28: cost per 1,000 761"),
    ("Parity, thresholds 0.206 for A and 0.615 for B: block rates 1.57\\,\\% and 1.65\\,\\%, FPR 0.47\\,\\% and "
     "0.15\\,\\%, precision 70.9\\,\\% and 91.4\\,\\%, cost \\$794", "s03_parity",
     "parity, thresholds 0.206 and 0.615: cost per 1,000 794"),
    ("block rates 1.57\\,\\% and 1.65\\,\\%", "s03_parity", "  A           1.57%   0.47%   61.7%      70.9%"),
    ("FPR 0.47\\,\\% and 0.15\\,\\%", "s03_parity", "  B           1.65%   0.15%   63.8%      91.4%"),
    ("raised B's threshold to 0.615; to block more of A's, it lowered A's to 0.206", "s03_parity",
     "thresholds 0.206 and 0.615"),
    ("the cost rose from \\$761 to \\$794 per 1\\,000 orders", "s03_parity", "cost per 1,000 794"),
    ("the single threshold already meets it to within its interval: 0.31\\,\\% against 0.30\\,\\%", "s03_parity",
     "  B           1.92%   0.30%   68.8%      84.6%"),
    ("region A blocks every order above 0.205, region B blocks 85\\,\\% of its orders above 0.175", "s04_odds",
     "equalised odds, A 100% above 0.205, B 85% above 0.175: cost per 1,000 912"),
    ("FPR 0.47\\,\\% and 0.43\\,\\%, TPR 61.7\\,\\% and 60.6\\,\\%, cost \\$912 per 1\\,000 orders", "s04_odds",
     "  B           1.85%   0.43%   60.6%      77.2%"),
    ("TPR 61.7\\,\\% and 60.6\\,\\%", "s04_odds", "  A           1.57%   0.47%   61.7%      70.7%"),
    ("0.47\\,\\% against 0.43\\,\\% and 61.7\\,\\% against 60.6\\,\\%", "s04_odds", "0.43%   60.6%"),
    ("expected calibration errors of 0.0025 and 0.0022", "s05_calibration",
     "expected calibration error: A 0.0025, B 0.0022"),
    ("region A's orders are fraud 20.7\\,\\% of the time for a mean score of 0.307, region B's 29.5\\,\\% for 0.309",
     "s05_calibration", "  scores 0.20-0.50    0.307  0.207     203       0.309  0.295     122"),
    ("on 203 and 122 orders", "s05_calibration", "0.207     203       0.309  0.295     122"),
    ("parity blocks orders that are fraud 15\\,\\% of the time in A and 75\\,\\% in B", "s05_calibration",
     "  parity          A 15% of 68, B 75% of 12"),
    ("on 12 and 68 orders", "s05_calibration", "A 15% of 68, B 75% of 12"),
    ("FPR 0.313\\,\\% in A and 0.304\\,\\% in B", "s06_impossible",
     "  A           1.81%      77.8%  59.8%  0.313%       0.313%"),
    ("0.304\\,\\% in B", "s06_impossible", "  B           2.36%      84.6%  68.8%  0.304%       0.304%"),
    ("B would block 0.413\\,\\% of its good orders, 1.32 times A's rate, the ratio of the two regions' odds of fraud",
     "s06_impossible", "B with A's precision and TPR would have FPR 0.413%, 1.32 times A's,"),
    ("the ratio of the two regions' odds of fraud", "s06_impossible",
     "  the ratio of the two regions' odds of fraud, 1.32"),
    ("The mean score of good orders is 0.0088 in A and 0.0081 in B; of frauds, 0.5531 and 0.6396",
     "s06_impossible", "  region A                         0.0088   0.5531"),
    ("0.5531 and 0.6396", "s06_impossible", "  region B                         0.0081   0.6396"),
    ("its frauds' mean scores are 0.553 and 0.640", "s06_impossible", "0.6396"),
    ("The postcode's first digit predicts the region with an AUC of 0.969", "s07_proxy",
     "region from the postcode's first digit: AUC 0.969"),
    ("With the region, the model blocks 1.39\\,\\% of A and 1.92\\,\\% of B; without it, 1.59\\,\\% and 2.11\\,\\%; "
     "without it and with the digit, 1.48\\,\\% and 2.00\\,\\%", "s07_proxy",
     "without region                         1.59%         2.11%             766"),
    ("1.48\\,\\% and 2.00\\,\\%", "s07_proxy", "without region, with prefix            1.48%         2.00%             747"),
    ("The block rates are 1.59\\,\\% and 2.11\\,\\%, the gap of half a point as before", "s07_proxy",
     "with region                            1.39%         1.92%             761"),
    ("predicts it with an AUC of 0.969, a proxy", "s07_proxy", "AUC 0.969"),
    ("a district, C, of 1\\,591 orders on the test days", "s08_small_group", "district C: 1,591 orders, 58 frauds"),
    ("Region B: 796 frauds, TPR 68.84\\,\\% [65.60, 71.89]", "s08_small_group", "  TPR   68.84%  [65.60%, 71.89%]"),
    ("District C: 58 frauds, TPR 79.31\\,\\% [67.15, 89.37], FPR 0.33\\,\\% [0.07, 0.59]", "s08_small_group",
     "  TPR   79.31%  [67.15%, 89.37%]"),
    ("FPR 0.33\\,\\% [0.07, 0.59]", "s08_small_group", "  FPR    0.33%  [0.07%, 0.59%]"),
    ("needs 82 frauds, about 3\\,487 orders; within 2 points, 2\\,060 frauds and 87\\,170 orders", "s08_small_group",
     "TPR within +-10%: 82 frauds, 3,487 orders"),
    ("2\\,060 frauds and 87\\,170 orders", "s08_small_group", "TPR within +-2%: 2,060 frauds, 87,170 orders"),
    ("79.3\\,\\% of the time against 68.8\\,\\% for region B as a whole", "s08_small_group", "79.31%"),
    ("Its interval, 67.2\\,\\% to 89.4\\,\\%, covers region B's rate; its false-positive interval, 0.07\\,\\% to "
     "0.59\\,\\%", "s08_small_group", "[0.07%, 0.59%]"),
    ("82 frauds for 10 points, 330 for 5", "s08_small_group", "TPR within +-5%: 330 frauds, 13,947 orders"),
    ("block rate $+0.54$ points [$+0.38$, $+0.72$], FPR $-0.01$ [$-0.08$, $+0.07$], TPR $+9.00$ [$+4.34$, "
     "$+14.26$], precision $+6.74$ [$+2.65$, $+10.50$]", "s09_audit", "block rate +0.54% [+0.38%, +0.72%]"),
    ("FPR $-0.01$ [$-0.08$, $+0.07$]", "s09_audit", "FPR        -0.01% [-0.08%, +0.07%]"),
    ("TPR $+9.00$ [$+4.34$, $+14.26$]", "s09_audit", "TPR        +9.00% [+4.34%, +14.26%]"),
    ("precision $+6.74$ [$+2.65$, $+10.50$]", "s09_audit", "precision  +6.74% [+2.65%, +10.50%]"),
    ("Parity's FPR gap is $-0.32$ [$-0.39$, $-0.26$]", "s09_audit", "FPR        -0.32% [-0.39%, -0.26%]"),
    ("equalised odds' TPR gap is $-1.16$ [$-6.19$, $+4.44$]", "s09_audit", "TPR        -1.16% [-6.19%, +4.44%]"),
    ("it is checked again in 90 days", "s09_audit", "review in 90 days"),
    ("the cost of \\$761 and each region's FPR and TPR from the run", "s10_cards", "  cost per 1,000       761"),
    ("A datasheet in seven sections", "s10_cards", "  maintenance          frozen with the lab module"),
    ("The card is refused: its review date is missing", "s10_cards", "refused: no field may be empty: review"),
    ("\\$761 per 1\\,000 orders for one threshold, \\$794 for parity, \\$912 for equalised odds", "s04_odds",
     "cost per 1,000 912"),
    ("eleven inputs", "s10_cards", "LightGBM, 100 trees, 11 inputs"),
]
FIGCLAIMS = [
    ("region B (3.2 points, 796 frauds) and district C (11.1 points, 58 frauds)", "groups.csv", "B,796,3.15"),
    ("district C (11.1 points, 58 frauds)", "groups.csv", "C,58,11.11"),
    ("a true-positive rate of 68.8\\,\\%", "width.csv", "20,20.30"),
    ("parity moves the false-positive rates three to one apart", "rules.csv", "parity,0.465,0.146,"),
]
ARITHMETIC = [
    ("three times the 0.15\\,\\% of region B", round(0.465 / 0.146) == 3),
    ("blocked three times as often as those of the second", round(0.465 / 0.146) == 3),
    ("it costs \\$151 per 1\\,000 orders more than the single threshold", 912 - 761 == 151),
    ("Equalised odds closes both rate gaps for \\$151 per 1\\,000 orders", 912 - 761 == 151),
    ("region B's frauds are caught 9 points more often", round(68.84 - 59.85) == 9),
    ("a score of 0.3 means 21\\,\\% fraud in region A and 30\\,\\% in region B", round(20.7) == 21 and round(29.5) == 30),
    ("about one time in seven", round(1 / 0.15) == 7),
    ("three times in four", round(4 * 0.75) == 3),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "src", "line"), FIGCLAIMS)
def test_figure_claim(phrase, src, line):
    assert phrase in TEX, phrase
    assert line in (FIG / src).read_text(encoding="utf8"), line


def test_figures_in_range():
    with open(FIG / "rules.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert all(0 <= float(r[c]) <= 0.6 for r in rows for c in ("fpr_A", "fpr_B"))
    assert all(0 <= float(r[c]) <= 80 for r in rows for c in ("tpr_A", "tpr_B"))
    with open(FIG / "reliability.csv", encoding="utf8") as f:
        rel = list(csv.DictReader(f))
    assert all(0.001 <= float(r[c]) <= 1.3 for r in rel for c in ("score_A", "fraud_A", "score_B", "fraud_B"))
    with open(FIG / "width.csv", encoding="utf8") as f:
        width = list(csv.DictReader(f))
    assert all(18 <= int(r["frauds"]) <= 3300 and 0 <= float(r["half"]) <= 22 for r in width)


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
