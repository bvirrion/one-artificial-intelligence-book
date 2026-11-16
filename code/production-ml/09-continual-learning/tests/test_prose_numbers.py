"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/09-continual-learning.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/09-continual-learning"

CLAIMS = [
    ("trains 120 models instead of 4", "s02_cadence", "              1      120             711"),
    ("lowers the cost from \\$740 to \\$711 per 1\\,000 orders", "s02_cadence", "             30        4             740"),
    ("Never retraining it costs \\$777", "s02_cadence", "          never        1             777"),
    ("the second December costs \\$1\\,144 per 1\\,000 orders, against \\$710 the first", "s07_forget",
     "first December: cost per 1,000 710"),
    ("the second December costs \\$1\\,144", "s07_forget", "second December: cost per 1,000 1144"),
    ("\\$694 against \\$712 on days 360 to 419", "s01_stale", "360-419   694        712    707        608"),
    ("\\$608 against \\$707, \\$565 against \\$677", "s01_stale", "420-479   659        668    677        565"),
    ("from day 360 the kept model pays \\$69 to \\$123 per 1\\,000 orders more", "s01_stale",
     "480-539   787        798    789        666"),
    ("\\$69 to \\$123", "s01_stale", "600-659   683        680    706        637"),
    ("every 90 days, \\$764 with 2 models", "s02_cadence", "             90        2             764"),
    ("every 7 days, \\$733 with 18", "s02_cadence", "              7       18             733"),
    ("Over 105\\,947 orders", "s02_cadence", "days 300-419, 105,947 orders"),
    ("92\\,\\% of the window's frauds are labelled and the cost is \\$733", "s03_label_delay",
     "30 days and older                            92%             733"),
    ("on orders 14 days and older, 86\\,\\% and \\$708", "s03_label_delay",
     "14 days and older                            86%             708"),
    ("on all orders, 74\\,\\% and \\$752", "s03_label_delay", " 0 days and older                            74%             752"),
    ("\\$800, \\$748 and \\$704 for windows of 30, 90 and 270 days, \\$723 for the growing window", "s04_window",
     "sliding, 30 days                      800           733"),
    ("With fraud moving: \\$733, \\$684, \\$662 and \\$677", "s04_window", "growing, from day 0                   723           677"),
    ("\\$662 and \\$677", "s04_window", "sliding, 270 days                     704           662"),
    ("With a half-life of 90 days: \\$713 on the quiet shop and \\$684 with fraud moving", "s05_weights",
     "half-life 90 days                     713           684"),
    ("with 30 days, \\$758 and \\$694", "s05_weights", "half-life 30 days                     758           694"),
    ("The frozen model's app-minus-desktop weight stays at $-0.48$; the online model's rises to $+1.44$ by day 599",
     "s06_online", "540-599         789 (-0.48)         740 (+1.44)         784 (-0.40)"),
    ("\\$676 against \\$720 on days 420 to 479", "s06_online", "420-479         720 (-0.48)         676 (+1.17)"),
    ("With a step of 0.01 the weight moves to $-0.36$", "s06_online", "945 (-0.36)"),
    ("by day 299 the app is riskier than a desktop", "s06_online", "240-299         928 (-0.48)         914 (+0.09)"),
    ("by \\$31 to \\$57 per 1\\,000 orders", "s06_online", "360-419         778 (-0.48)         747 (+0.72)"),
    ("\\$31 to \\$57", "s06_online", "480-539         895 (-0.48)         838 (+1.36)"),
    ("worse than the frozen model by \\$80", "s06_online", "660-719         953 (-0.48)        1033 (+1.41)"),
    ("The weight of a December phone order is 0 on day 333, 0.26 on day 394", "s07_forget",
     "394             -0.90           -0.76           -1.36           -0.38            0.26"),
    ("0.17 on day 545 and 0.11 on day 698", "s07_forget",
     "698             -0.13           -1.42           -1.52           -0.16            0.11"),
    ("Without replay the second December costs \\$1\\,144 per 1\\,000 orders; with 10\\,\\% replay, \\$902; with 30\\,\\%, "
     "\\$861. Days 395 to 698 cost \\$772, \\$774 and \\$778", "s08_rehearsal",
     "replay  30%                     861           778"),
    ("with 10\\,\\% replay, \\$902", "s08_rehearsal", "replay  10%                     902           774"),
    ("The largest Fisher terms are the card's and the account's age, 0.092 each", "s09_ewc",
     "log_card_age 0.092, log_account_age 0.092"),
    ("At strength 100 the second December costs \\$845 per 1\\,000 orders against \\$1\\,144, the rest of the year \\$785 "
     "against \\$772, and the December phone weight stays at 0.26", "s09_ewc",
     "     100              845           785                       0.26"),
    ("At strength 10 the second December costs \\$847 and days 395 to 544 \\$787, against \\$1\\,144 and \\$771 without "
     "the penalty; the app-minus-desktop weight on day 545 is 0.63 against 1.37", "s10_ewc_cost",
     "      10              847           787                          0.63"),
    ("against 1.37", "s10_ewc_cost", "       0             1144           771                          1.37"),
    ("Over 208\\,126 orders: never retrained, \\$748 per 1\\,000; every 30 days, \\$684 with 8 models; every 7 days, \\$683 "
     "with 35", "s11_triggers", "every 30 days                         8             684"),
    ("every 7 days, \\$683 with 35", "s11_triggers", "every 7 days                         35             683"),
    ("The trigger at 3.0 standard deviations never fires", "s11_triggers",
     "when the block rate moves 3.0 sd      1             748"),
    ("at 2.0 it retrains 4 times, 5 models and \\$690", "s11_triggers", "when the block rate moves 2.0 sd      5             690"),
    ("at 1.5, 7 models and \\$664", "s11_triggers", "when the block rate moves 1.5 sd      7             664"),
]
FIGCLAIMS = [
    ("The grid's minimum is at 21 days", "interval.csv", "21,12,147310,153310"),
    ("every interval from 21 to 45 days costs within \\$2\\,600", "interval.csv", "45,6,152910,155910"),
    ("The cadences differ most after the move is complete", "monthly.csv", "435,672.8,585.9,570.9,551.1"),
    ("neither gets back to the first December's \\$710", "s07_forget.txt", "first December: cost per 1,000 710"),
    ("Both cures recover most of the \\$434", "s10_ewc_cost.txt", "     100              845           787"),
]
ARITHMETIC = [
    ("thirty times as many", 120 / 4 == 30),
    ("4\\,\\%.", round(29 / 740, 3) == 0.039),
    ("11 to 20\\,\\% of the fresh model's cost", round(69 / 637, 2) == 0.11 and round(112 / 565, 2) == 0.20
     and max(99 / 608, 112 / 565, 123 / 666, 119 / 653, 69 / 637, 111 / 831) < 0.2),
    ("Retraining monthly instead of never saves \\$37 per 1\\,000 orders; weekly instead of monthly, \\$7 more for 14 more "
     "models; daily instead of weekly, \\$22 more for 102 more", 777 - 740 == 37 and 740 - 733 == 7 and 733 - 711 == 22
     and 120 - 18 == 102 and 18 - 4 == 14),
    ("is worth about \\$3\\,100, about \\$26 per extra model", round(29 * 105.947) == 3072 and round(29 * 105.947 / 116) == 26),
    ("about 450 frauds", True),
    ("from day 363 all of them come from the app", math.ceil(180 + 365 / 2) == 363),
    ("\\$434 more than the first", 1144 - 710 == 434),
    ("\\$283 of it at 30\\,\\%, and costs \\$6 per 1\\,000 orders", 1144 - 861 == 283 and 778 - 772 == 6),
    ("days 395 to 544 cost \\$16 more per 1\\,000 orders", 787 - 771 == 16),
    ("replay \\$6 per 1\\,000 orders over the rest of the year and the penalty \\$13 to \\$16", 785 - 772 == 13),
    ("a weight with $s_j = 10 \\times 0.092$ keeps about half", round(1 / (1 + 0.92), 2) == 0.52),
    ("as soon as $\\eta s_j > 2$", abs(1 - 2.01) > 1),
    ("a logistic model with 21 weights", True),
    ("costs within \\$2\\,600, 1.7\\,\\%, of the minimum", 155910 - 153310 == 2600 and round(2600 / 153310, 3) == 0.017),
    ("formula: $T^* = 42$ days", round(math.sqrt(2000 * 500 / (867 * 0.64))) == 42),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "csv", "line"), FIGCLAIMS)
def test_figure_claim(phrase, csv, line):
    assert phrase in TEX, phrase
    src = OUT / csv if csv.endswith(".txt") else FIG / csv
    assert line in src.read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
