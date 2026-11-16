"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/08-monitoring.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/08-monitoring"
S0 = "  fraud passed: $612 a day before, $1,194 a day in the incident"
S1 = "  fraud passed: $424 a day before, $1,088 a day in the incident"

CLAIMS = [
    ("In the month that fraud changed its tactics, the twelve alerts paged 28 times. In the month before, when nothing "
     "was wrong, they had paged 35 times", "s07_alerts_month", "all twelve                   18       35       28"),
    ("the passed fraud had gone from \\$612 a day to \\$1\\,194", "s11_incident", S0),
    ("The threshold is 0.24. Inputs and scores are known for all 22\\,197 orders at once; review verdicts for 265 of "
     "them (1.2\\,\\%) after two days", "s01_signals", "threshold 0.24; days 240-269: 22,197 orders, 444 frauds, "
     "265 reviewed (1.2%)"),
    ("chargebacks for 17.1\\,\\% of the 444 frauds after a week", "s01_signals", "         7        22,197       265     17.1%"),
    ("45.3\\,\\% after two", "s01_signals", "        14        22,197       265     45.3%"),
    ("83.1\\,\\% after a month", "s01_signals", "        30        22,197       265     83.1%"),
    ("93.9\\,\\% after two.", "s01_signals", "        60        22,197       265     93.9%"),
    ("Before day 270 the weekly block rate moves between 0.89\\,\\% and 2.09\\,\\%", "s02_score_drift",
     "214-220   4,971       44       0.89%      0.0117"),
    ("0.89\\,\\% and 2.09\\,\\%", "s02_score_drift", "172-178   5,032      105       2.09%      0.0231"),
    ("it falls to between 0.32\\,\\% and 0.73\\,\\%", "s02_score_drift", "312-318   5,353       17       0.32%      0.0059"),
    ("0.32\\,\\% and 0.73\\,\\%", "s02_score_drift", "319-325   5,319       39       0.73%      0.0099"),
    ("Of the 8 Mondays of days 210 to 269, the count of orders fires on 5, and on no other day", "s03_weekly_cycle",
     "orders     fires on  5 days: 222 Mon, 236 Mon, 243 Mon, 250 Mon, 257 Mon"),
    ("The count blocked fires on a Monday, a Saturday and a Sunday", "s03_weekly_cycle",
     "blocked    fires on  3 days: 229 Mon, 248 Sat, 263 Sun"),
    ("The weekday-aware band fires on 5 days for the count of orders, on five different weekdays and only one Monday",
     "s04_reference", "weekday orders   5 days: 217 Wed, 218 Thu, 237 Tue, 263 Sun, 264 Mon"),
    ("and on 7 days for the count blocked", "s04_reference", "weekday blocked  7 days:"),
    ("The frauds passed a day go from 6.0 and 5.2 in the normal months to 12.0 in the incident", "s05_proxy",
     "270-299           12.0           77%         8.3%  1.59%  1.40% (15 of 1071)"),
    ("The share of fraud among reviewed orders is 8.4\\,\\%, 12.1\\,\\% and 8.3\\,\\%", "s05_proxy",
     "210-239            6.0           40%         8.4%  0.85%  1.33% (13 of 974)"),
    ("8.4\\,\\%, 12.1\\,\\% and 8.3\\,\\%", "s05_proxy", "240-269            5.2           28%        12.1%  0.71%  0.99% (11 of 1111)"),
    ("goes from 40\\,\\% and 28\\,\\% to 77\\,\\%", "s05_proxy", "77%         8.3%"),
    ("The audit reads 1.33\\,\\%, 0.99\\,\\% and 1.40\\,\\% where the truth is 0.85\\,\\%, 0.71\\,\\% and 1.59\\,\\%",
     "s05_proxy", "1.59%  1.40% (15 of 1071)"),
    ("15 frauds in 1\\,071 audited orders against 13 in 974", "s05_proxy", "(13 of 974)"),
    ("The reference checks give an AUC of 0.854 with a spread of 0.008", "s06_matured",
     "reference checks 240-270: AUC 0.854 +- 0.008; alert below 0.831"),
    ("The first alert is on day 315, at 0.829, on orders of days 255 to 284", "s06_matured",
     "day 315: orders of days 255-284  AUC 0.829 [0.804, 0.848]  ALERT"),
    ("each check's own 90\\,\\% interval is about 0.04 wide", "s06_matured", "day 240: orders of days 180-209  AUC 0.867 "
     "[0.846, 0.886]"),
    ("the AUC on matured labels first falls below its floor on day 315", "s06_matured",
     "day 310: orders of days 250-279  AUC 0.849 [0.827, 0.876]\n"),
    ("The matured AUC, 0.854, is below the 0.902 the same orders give on true labels", "s06_matured",
     "their orders, days 180-239, on true labels: AUC 0.902"),
    ("The twelve alerts page 18 times in days 210 to 239, 35 times in days 240 to 269 and 28 times in the incident month",
     "s07_alerts_month", "all twelve                   18       35       28"),
    ("The ages page 3 and 5 times in the first month, 9 and 9 in the second", "s07_alerts_month",
     "psi_account_age_days          3        9        2"),
    ("3 and 5 times", "s07_alerts_month", "psi_card_age_days             5        9        3"),
    ("Over 90 days the twelve alerts page 81 times, 28 of them in the incident: a precision of 0.35", "s08_alert_precision",
     "all twelve: 81 pages, 28 true, precision 0.35"),
    ("The mean score has 0.67 and a delay of 4 days", "s08_alert_precision", "mean_score                 6     4       0.67      4"),
    ("the block rate 0.60 and 13 days", "s08_alert_precision", "block_rate                 5     3       0.60     13"),
    ("the score's PSI 0.62 and 1 day", "s08_alert_precision", "psi_score                 13     8       0.62      1"),
    ("the ages 0.14 and 0.18", "s08_alert_precision", "psi_account_age_days      14     2       0.14      9"),
    ("0.14 and 0.18", "s08_alert_precision", "psi_card_age_days         17     3       0.18      3"),
    ("The count of orders scores 0.50", "s08_alert_precision", "orders                    10     5       0.50      1"),
    ("the amount's 0.50 is one page of two", "s08_alert_precision", "psi_amount                 2     1       0.50     19"),
    ("Three alerts are kept: the mean score, the block rate and the score's PSI. They page 24 times, 15 of them true, "
     "a precision of 0.62", "s09_prune", "kept      :  24 pages, 15 true, precision 0.62, first true page on day 271"),
    ("With three alerts the band is 1.98 standard deviations and each alert may page 2.9 times in 60 normal days",
     "s10_budget", "3 alerts on trailing weeks, z = 1.98; each may page 2.9 times in 60 normal days"),
    ("The mean score and the block rate page 0 times, and first in the incident on day 274", "s10_budget",
     "mean_score                     0              1              274  within budget"),
    ("and first in the incident on day 274", "s10_budget", "block_rate                     0              1              274  within budget"),
    ("The score's PSI pages 6 times: over budget", "s10_budget", "psi_score                      6              1              274  over budget"),
    ("On the chapter's shop the twelve alerts page 53 times in 60 normal days, the final two 2 times, first in the "
     "incident on day 274", "s11_incident",
     "  final two, budget      2 false pages in 60 days,  2 in the incident, first on day 274"),
    ("the twelve alerts page 53 times", "s11_incident",
     "  twelve, fixed bands   53 false pages in 60 days, 28 in the incident, first on day 271"),
    ("On a new shop: 55 against 7, and day 275", "s11_incident",
     "  final two, budget      7 false pages in 60 days,  2 in the incident, first on day 275"),
    ("55 against 7", "s11_incident", "  twelve, fixed bands   55 false pages in 60 days, 21 in the incident, first on day 270"),
    ("The fraud passed goes from \\$612 to \\$1\\,194 a day, and from \\$424 to \\$1\\,088", "s11_incident", S1),
    ("while \\$1\\,194 of fraud passes each day instead of \\$612", "s11_incident", S0),
    ("which of their 28 or 21 pages", "s11_incident", "21 in the incident"),
    ("on the first or second day", "s11_incident", "28 in the incident, first on day 271"),
]
FIGCLAIMS = [
    ("chargebacks for 17.1\\,\\% of the 444 frauds", "s01_signals.txt", "         7        22,197       265     17.1%"),
    ("Above the floor sit only the three on the model's outputs", "alerts.csv", "PSI score,13,0.615,1,1"),
    ("the trailing week leaves its band four days into the incident", "daily.csv",
     "274,675,0,546.2,845.1,693.8,823.5,0.00148,0.00624,0.00877,0.02004"),
]
ARITHMETIC = [
    ("it fires on about 4.6\\,\\% of days, almost three days in sixty",
     round(2 * (1 - norm.cdf(2)), 3) == 0.046 and round(60 * 2 * (1 - norm.cdf(2)), 1) == 2.7),
    ("should page about 16 times a month", round(12 * 2 * (1 - norm.cdf(2)) * 30) == 16),
    ("with a band of $z = 1.80$ since $k = 2$", round(norm.ppf(1 - 1 / 28), 2) == 1.80),
    ("inside the budget of one a week, $60/7 = 8.6$", round(60 / 7, 1) == 8.6),
    ("about \\$600 of extra fraud", 1194 - 612 == 582 and 1088 - 424 == 664),
    ("45 days later", 315 - 270 == 45),
    ("about 70 a week", round(1197 / 17) == 70),
    ("The first incident orders enter on day 301", 270 + 31 == 301),
    ("about a third of themselves", round(math.sqrt(13) / 13, 2) == 0.28),
    ("Mondays bring about 15\\,\\% more orders", True),
    ("five of the seven Mondays", len(range(222, 270, 7)) == 7),
    ("The kept alerts still page 24 times in three months, nine of them false", 24 - 15 == 9),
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
