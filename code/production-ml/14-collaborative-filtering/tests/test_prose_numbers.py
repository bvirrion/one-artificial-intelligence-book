"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/14-collaborative-filtering.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/14-collaborative-filtering"

CLAIMS = [
    ("101\\,294 views by 5\\,000 customers", "s01_catalogue", "5,000 users, 2,000 items, 101,294 views in 120 days"),
    ("The median customer views 15 items, the heaviest 189.", "s01_catalogue",
     "views per user: median 15, mean 20.3, most 189"),
    ("27.6\\,\\% of views end in a purchase", "s01_catalogue", "27.6% of views end in a purchase"),
    ("The top 1\\,\\% of items, 20 of them, take 27.3\\,\\% of the views; the top 10\\,\\% take 58.4\\,\\%",
     "s01_catalogue", "the top 10% of items take 58.4% of the views"),
    ("20 of them, take 27.3\\,\\%", "s01_catalogue", "the top 1% of items take 27.3% of the views"),
    ("83\\,006 user-item pairs seen out of 10 million, a density of 0.83\\,\\%", "s02_matrix",
     "83,006 pairs seen, a density of 0.83%"),
    ("10 items were never viewed; 11.0\\,\\% of the pairs were viewed more than once; 581 customers viewed fewer than "
     "5 items", "s02_matrix", "users with fewer than 5 items: 581"),
    ("10 items were never viewed", "s02_matrix", "items never viewed: 10"),
    ("11.0\\,\\% of the pairs", "s02_matrix", "pairs viewed more than once: 11.0%"),
    ("The matrix is 99.17\\,\\% empty", "s02_matrix", "a density of 0.83%"),
    ("96\\,313 training views and 4\\,061 customers", "s03_popular",
     "96,313 training views; 4,061 users with a new item held out"),
    ("18.12\\,\\% of them, with an interval of 16.92\\,\\% to 19.28\\,\\%", "s03_popular",
     "popularity     recall at 20 0.1812 [0.1692, 0.1928]"),
    ("recall at 20 of 19.43\\,\\%", "s04_svd", "svd, 16        recall at 20 0.1943 [0.1825, 0.2071]"),
    ("Its mean score is 0.228 on viewed pairs and 0.0063 on the others", "s04_svd",
     "svd's mean score: 0.228 on viewed pairs, 0.0063 on the others"),
    ("scores the viewed pairs 0.988 and the unviewed ones 0.862; 96.3\\,\\% of unviewed pairs score above 0.5",
     "s05_sgd", "unviewed pairs scored above 0.5: 96.3%"),
    ("0.988 and the unviewed ones 0.862", "s05_sgd", "mean score 0.988 on viewed pairs, 0.862 on the others"),
    ("Its recall at 20 is 1.28\\,\\%", "s05_sgd", "observed only  recall at 20 0.0128 [0.0094, 0.0163]"),
    ("a recall at 20 of 1.28\\,\\% against 18.12\\,\\% for the best sellers", "s05_sgd", "0.0128"),
    ("1\\,042\\,028 for factors that score everything 0, 7\\,657\\,768 for the observed-only factorisation, and "
     "647\\,809 for the SVD's", "s06_negatives", "weighted loss, observed-only factors: 7,657,768"),
    ("1\\,042\\,028 for factors", "s06_negatives", "weighted loss, all scores 0: 1,042,028"),
    ("647\\,809 for the SVD's", "s06_negatives", "weighted loss, svd factors: 647,809"),
    ("falls from 938\\,120 after the first iteration to 592\\,613 after the second and 546\\,811 after the tenth",
     "s07_als", "  iteration  2: weighted loss 592,613"),
    ("938\\,120 after the first", "s07_als", "  iteration  1: weighted loss 938,120"),
    ("546\\,811 after the tenth", "s07_als", "  iteration 10: weighted loss 546,811"),
    ("ALS 24.60\\,\\% with an interval of 23.34\\,\\% to 25.91\\,\\%", "s07_als",
     "als, 16        recall at 20 0.2460 [0.2334, 0.2591]"),
    ("On a random view: popularity 17.52\\,\\%, SVD 21.72\\,\\%, ALS 26.10\\,\\%.", "s08_random_split",
     "  random view        0.1752      0.2172      0.2610"),
    ("On the last view: popularity 18.12\\,\\%, SVD 19.43\\,\\%, ALS 24.60\\,\\%.", "s08_random_split",
     "  last view          0.1812      0.1943      0.2460"),
    ("popularity 18.12\\,\\% and 0.1109", "s09_compare", "  popularity       0.1812        0.1109            100%"),
    ("SVD 19.43\\,\\% and 0.2538", "s09_compare", "  svd, 16          0.1943        0.2538"),
    ("ALS with 16 factors 24.60\\,\\% and 0.2559", "s09_compare", "  als, 16          0.2460        0.2559"),
    ("ALS with 2 factors 22.19\\,\\% and 0.1672, every item from the 100 most viewed", "s09_compare",
     "  als, 2           0.2219        0.1672            100%           89"),
    ("the oracle 12.02\\,\\% and 0.4262, with 1\\,077 distinct items shown", "s09_compare",
     "  oracle           0.1202        0.4262             12%        1,077"),
    ("it shows 89 distinct items to 4\\,061 customers", "s09_compare", "100%           89"),
    ("The true utility of what it recommends is 0.1672", "s09_compare", "0.1672"),
    ("its utility, 0.2538, is the same as ALS's to the second decimal", "s09_compare", "0.2538"),
    ("With no view, both rows are the best sellers, 18.4\\,\\%.", "s10_cold_user",
     "         0        0.184          0.184"),
    ("After one view the folded-in model falls to 15.4\\,\\% against 18.6\\,\\% for popularity", "s10_cold_user",
     "         1        0.186          0.154"),
    ("it is at 18.0\\,\\% against 18.6\\,\\% after two", "s10_cold_user", "         2        0.186          0.180"),
    ("passes after three, 19.6\\,\\% against 18.8\\,\\%", "s10_cold_user", "         3        0.188          0.196"),
    ("reaches 24.8\\,\\% after ten", "s10_cold_user", "        10        0.190          0.248"),
    ("16 items have no training view, all launched after day 0; their rows of $Y$ are all zero", "s11_cold_item",
     "items with no training view: 16; launched after day 0: 16"),
    ("a correlation of 0.571 with its own row and 0.592 with its category's mean; a never-viewed item's category "
     "mean reaches 0.612", "s11_cold_item", "  a known item, its own row:            0.571"),
    ("0.592 with its category's mean", "s11_cold_item", "  a known item, its category's mean:    0.592"),
    ("reaches 0.612", "s11_cold_item", "  a never-viewed item, category's mean: 0.612"),
]
ARITHMETIC = [
    ("the observed-only model is seven times worse than predicting nothing at all", 7 <= 7657768 / 1042028 < 8),
    ("the SVD beats the best sellers by 4.2 points of recall", round(100 * (0.2172 - 0.1752), 1) == 4.2),
    ("its lead is 1.3 points", round(100 * (0.1943 - 0.1812), 1) == 1.3),
    ("beats the popularity baseline by 4 points of recall", round(100 * (0.2219 - 0.1812)) == 4),
    ("two thirds of the 16-factor model's", round(0.1672 / 0.2559, 2) in (0.65, 0.66, 0.67)),
    ("a fourteenth of the baseline's", round(0.1812 / 0.0128) == 14),
    ("for the 1\\,990 items viewed at least once", 2000 - 10 == 1990),
    ("Eighteen customers in a hundred", round(100 * 0.1812) == 18),
    ("a step of 0.2 points is one customer", 100 / 500 == 0.2),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_figures_in_range():
    with open(FIG / "popularity.csv", encoding="utf8") as f:
        pop = list(csv.DictReader(f))
    assert len(pop) == 1990 and int(pop[0]["views"]) > 1000 and all(int(r["views"]) >= 1 for r in pop)
    with open(FIG / "recall_k.csv", encoding="utf8") as f:
        rk = list(csv.DictReader(f))
    assert len(rk) == 50 and rk[19]["last_pop"] == "0.1812" and rk[19]["random_als"] == "0.2610"
    assert all(0 <= float(v) <= 0.42 for r in rk for k, v in r.items() if k != "k")
    with open(FIG / "cold.csv", encoding="utf8") as f:
        cold = list(csv.DictReader(f))
    assert cold[1]["als"] == "0.1540" and cold[10]["als"] == "0.2480"
    assert all(0.12 <= float(r[c]) <= 0.27 for r in cold for c in ("pop", "als"))


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
