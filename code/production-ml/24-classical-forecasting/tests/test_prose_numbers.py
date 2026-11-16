"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output (both with their whitespace collapsed); then the arithmetic the
prose does on them, and the figures' data against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/24-classical-forecasting.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/production-ml/24-classical-forecasting"


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split())


CLAIMS = [
    ("20 stores over 730 days, from 168 to 1\\,019 units a store-day", "s01_series",
     "20 stores, 730 days; units a store-day 168 to 1019"),
    ("Monday 0.93, Tuesday 0.89, Wednesday 0.88, Thursday 0.92, Friday 1.07, Saturday "
     "1.28, Sunday 1.03", "s01_series",
     "Mon 0.93 Tue 0.89 Wed 0.88 Thu 0.92 Fri 1.07 Sat 1.28 Sun 1.03"),
    ("The second year sells 1.236 times the first", "s01_series",
     "second year over first: 1.236"),
    ("Holidays on days 0, 358, 359, 365, 723 and 724 sell 0.33 of a usual day",
     "s01_series", "holidays on days 0, 358, 359, 365, 723, 724: 0.33 of a usual day"),
    ("the eight days before each year-end sell 1.54", "s01_series",
     "before the year-end holidays: 1.54"),
    ("naive 204.4, 162.0, 58.6, 61.5; seasonal naive 75.5, 68.3, 58.6, 61.5",
     "s02_naive", "naive 204.4 162.0 58.6 61.5 seasonal naive 75.5 68.3 58.6 61.5"),
    ("mean of the history 177.0, 216.4 at day 1, 371.8 at day 7, 393.2 at day 14",
     "s03_mean", "mean of the history 177.0 216.4 371.8 393.2"),
    ("mean of the last 28 days 90.4, 68.3, 216.9, 238.3", "s03_mean",
     "mean of the last 28 days 90.4 68.3 216.9 238.3"),
    ("Alpha from 0.10 to 0.14", "s04_ses", "alpha 0.10 to 0.14"),
    ("Simple exponential smoothing: 92.6 over the 14 days, 58.8 at day 1, 195.3 at day "
     "7, 216.7 at day 14", "s04_ses", "simple exponential smoothing 92.6 58.8 195.3 216.7"),
    ("Holt-Winters with alpha 0.1, beta 0.05, gamma 0.2: 61.2 over the 14 days, 58.5 at "
     "day 1, 56.8 at day 7, 53.8 at day 14", "s05_hw",
     "alpha 0.1, beta 0.05, gamma 0.2"),
    ("Holt-Winters with alpha", "s05_hw", "Holt-Winters 61.2 58.5 56.8 53.8"),
    ("29 origins, days 548 to 716", "s06_backtest", "29 origins, days 548 to 716"),
    ("naive 125.7, 104.9, 78.1, 102.4, day 716 at 256", "s06_backtest",
     "naive 125.7 104.9 78.1 102.4 day 716 (256)"),
    ("seasonal naive 83.9, 76.5, 78.1, 102.4, day 716 at 243", "s06_backtest",
     "seasonal naive 83.9 76.5 78.1 102.4 day 716 (243)"),
    ("mean of the history 145.4, 140.7, 151.7, 147.5, day 710 at 326", "s06_backtest",
     "mean of the history 145.4 140.7 151.7 147.5 day 710 (326)"),
    ("mean of the last 28 days 96.0, 91.1, 97.1, 110.3, day 716 at 227", "s06_backtest",
     "mean of the last 28 days 96.0 91.1 97.1 110.3 day 716 (227)"),
    ("simple exponential smoothing 97.5, 97.1, 95.3, 108.8, day 716 at 228",
     "s06_backtest", "simple exponential smoothing 97.5 97.1 95.3 108.8 day 716 (228)"),
    ("Holt-Winters 69.7, 60.8, 69.0, 88.1, day 716 at 236", "s06_backtest",
     "Holt-Winters 69.7 60.8 69.0 88.1 day 716 (236)"),
    ("naive 1.979, plus or minus 0.260, 20.4\\,\\%", "s07_mase",
     "naive MASE 1.979 +- 0.260 MAPE 20.4 %"),
    ("seasonal naive 1.332, plus or minus 0.236, 14.0\\,\\%", "s07_mase",
     "seasonal naive MASE 1.332 +- 0.236 MAPE 14.0 %"),
    ("mean of the history 2.302, plus or minus 0.325, 20.7\\,\\%", "s07_mase",
     "mean of the history MASE 2.302 +- 0.325 MAPE 20.7 %"),
    ("28-day mean 1.516, plus or minus 0.207, 15.1\\,\\%", "s07_mase",
     "mean of the last 28 days MASE 1.516 +- 0.207 MAPE 15.1 %"),
    ("simple exponential smoothing 1.540, plus or minus 0.208, 15.5\\,\\%", "s07_mase",
     "simple exponential smoothing MASE 1.540 +- 0.208 MAPE 15.5 %"),
    ("Holt-Winters 1.107, plus or minus 0.240, 11.9\\,\\%", "s07_mase",
     "Holt-Winters MASE 1.107 +- 0.240 MAPE 11.9 %"),
    ("Store 0's 72 items: 0.219 of item-days sell nothing", "s07_mase",
     "store 0's 72 items on sale: 0.219 of item-days sell nothing"),
    ("Seasonal naive MASE 1.092, MAPE infinite, 86.8\\,\\% on sales days", "s07_mase",
     "seasonal naive MASE 1.092, MAPE over every day inf MAPE on days with sales 86.8 %"),
    ("28-day mean 0.879, infinite, 67.3\\,\\%", "s07_mase",
     "mean of the last 28 days MASE 0.879, MAPE over every day inf MAPE on days with "
     "sales 67.3 %"),
    ("cut by 30\\,\\% 0.882, infinite, 53.5\\,\\%", "s07_mase",
     "cut by 30 % MASE 0.882, MAPE over every day inf MAPE on days with sales 53.5 %"),
    ("Days with 1 or 2 units are 0.25 of the sales days and give 0.36 to 0.45 of the MAPE",
     "s07_mase", "0.45 of it from days with 1 or 2 units (0.25 of them)"),
    ("Days with 1 or 2 units are 0.25", "s07_mase",
     "0.36 of it from days with 1 or 2 units (0.25 of them)"),
    ("Shuffled 5-fold, lags 14, 21 and 28: MAE 54.0 on the last half year",
     "s08_shuffled", "shuffled 5-fold, lags (14, 21, 28): MAE 54.0 on the last half year"),
    ("Rolling origin, the same model: MAE 66.6 over 29 origins", "s08_shuffled",
     "rolling origin, the same model: MAE 66.6 over 29 origins"),
    ("One setting chosen on the scored weeks, alpha 0.05, beta 0.01, gamma 0.05: MAE 66.6",
     "s09_tuned_on_test",
     "one setting chosen on the scored weeks: alpha 0.05, beta 0.01, gamma 0.05; MAE 66.6"),
    ("a setting per store: 66.4", "s09_tuned_on_test",
     "a setting per store chosen on them: MAE 66.4"),
    ("chosen on them, one setting 80.5 and per store 80.2", "s09_tuned_on_test",
     "chosen on origins 15-29 themselves: one setting MAE 80.5, per store 80.2"),
    ("chosen on origins 1 to 14, one setting 80.6 and per store 81.5", "s09_tuned_on_test",
     "chosen on origins 1-14: one setting MAE 80.6, per store 81.5"),
    ("Linear regression on lags, weekday, trend and time of year: MAE 73.3",
     "s10_regression", "linear regression on lags, weekday, trend and time of year: MAE 73.3"),
    ("gradient boosting on the same: 65.3", "s10_regression",
     "gradient boosting on lags, weekday, trend and time of year: MAE 65.3"),
    ("Gradient boosting as before: MAE 65.3", "s11_holidays",
     "gradient boosting as before MAE 65.3"),
    ("with the holidays and the days before them: 62.8", "s11_holidays",
     "+ the holidays and the days before MAE 62.8"),
    ("with the other stores' sales that day as well: 59.5", "s11_holidays",
     "+ the other stores' sales that day MAE 59.5"),
    ("At origins 704, 710 and 716: 169.5 without the calendar, 145.6 with it",
     "s11_holidays", "origins (704, 710, 716): MAE 169.5 without the calendar, 145.6 with it"),
    ("naive 1.979, seasonal naive 1.332, 28-day mean 1.516, simple exponential smoothing "
     "1.540, Holt-Winters 1.107, gradient boosting with the calendar 0.999", "s12_league",
     "gradient boosting (all days 0.999)"),
    ("Holt-Winters 1.107, gradient boosting", "s12_league", "Holt-Winters (all days 1.107)"),
    ("seasonal naive runs from 1.20 to 1.62", "s12_league",
     "1.22 1.24 1.25 1.23 1.20 1.35 1.25 1.50 1.61 1.22 1.25 1.32 1.40 1.62"),
    ("Holt-Winters from 0.94 to 1.39", "s12_league",
     "0.97 0.99 1.00 0.98 0.94 1.07 1.10 1.30 1.39 1.03 1.02 1.13 1.20 1.39"),
    ("gradient boosting from 0.86 to 1.30", "s12_league",
     "0.89 0.91 0.93 0.87 0.86 0.94 0.96 1.21 1.30 0.95 0.91 0.96 1.02 1.26"),
]

ARITHMETIC = [
    ("against 84 for the rule", round(83.9) == 84),
    ("the same model's error was 67", round(66.6) == 67),
    ("Growth, 24\\,\\% a year", round(100 * 0.236) == 24),
    ("Saturday nearly half above Wednesday", 1.4 < 1.28 / 0.88 < 1.5),
    ("its error is nearly three times seasonal naive's", 2.6 < 204.4 / 75.5 < 3),
    ("wrong by 177 units on average", True),
    ("Saturday sells 45\\,\\% more than Wednesday", round(100 * (1.28 / 0.88 - 1)) == 45),
    ("it is wrong by more than 200 units", min(216.9, 238.3) > 200),
    ("An $\\alpha$ near 0.12 weighs about the last eight days", round(1 / 0.12) == 8),
    ("Holt-Winters beats seasonal naive by 19\\,\\% over the fortnight",
     round(100 * (1 - 61.2 / 75.5)) == 19),
    ("Holt-Winters's margin, 17\\,\\%", round(100 * (1 - 69.7 / 83.9)) == 17),
    ("prefers by 14 points", round(67.3 - 53.5) == 14),
    ("The cut forecast sells 32\\,\\% less than demand", round(100 * (1 - 0.68)) == 32),
    ("near 40\\,\\%", True),
    ("$\\pm 0.24$ for both", round(0.240, 2) == round(0.236, 2) == 0.24),
    ("66.6, 23\\,\\% more", round(100 * (66.6 / 54.0 - 1)) == 23),
    ("gain little, 0.1", round(80.6 - 80.5, 1) == 0.1),
    ("gain 0.3 there and lose 0.9 elsewhere",
     round(80.5 - 80.2, 1) == 0.3 and round(81.5 - 80.6, 1) == 0.9),
    ("Part of the 3.1 gap between 66.6 and 69.7", round(69.7 - 66.6, 1) == 3.1),
    ("cuts its error at the year-end origins by 14\\,\\%",
     round(100 * (1 - 145.6 / 169.5)) == 14),
    ("by 10\\,\\% over Holt-Winters", round(100 * (1 - 0.999 / 1.107)) == 10),
    ("Holt-Winters is 17\\,\\% better than seasonal naive",
     round(100 * (1 - 1.107 / 1.332)) == 17),
    ("days 723 and 724 are 8 and 9 days ahead", 716 + 8 - 1 == 723 and 716 + 9 - 1 == 724),
    ("day 723 is 14 days ahead", 710 + 14 - 1 == 723),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in out(stem), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    store = rows("store0.csv")
    assert [int(r["day"]) for r in store] == list(range(648, 704))
    assert all(r["hw"] == "nan" for r in store if int(r["day"]) < 690)
    assert all(r["hw"] != "nan" for r in store if int(r["day"]) >= 690)
    league = rows("league.csv")
    assert [int(r["h"]) for r in league] == list(range(1, 15))
    text = out("s12_league")
    for col, name in (("snaive", "seasonal naive"), ("hw", "Holt-Winters"),
                      ("gb", "gradient boosting"), ("ma", "mean of the last 28 days")):
        means = re.search(re.escape(name) + r" \(all days [\d.]+\) ((?:[\d.]+ ){14})",
                          text + " ").group(1).split()
        assert [r[col] for r in league] == means
