"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output (both with their whitespace collapsed); then the arithmetic the
prose does on them, and the figures' data against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/25-deep-forecasting.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/production-ml/25-deep-forecasting"


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split())


CLAIMS = [
    ("10\\,\\% of series under 0.09, median 3.36, 90\\,\\% under 19.5, largest 93.6",
     "s01_panel", "10 % of series under 0.09, median 3.36, 90 % under 19.5, largest 93.6"),
    ("Under 1 unit a day: 345 series, 0.012 of units, 0.76", "s01_panel",
     "345 series, 0.012 of units, 0.76"),
    ("1 to 10: 812 series, 0.303 of units, 0.14", "s01_panel",
     "812 series, 0.303 of units, 0.14"),
    ("Over 10: 343 series, 0.686 of units, 0.00", "s01_panel",
     "343 series, 0.686 of units, 0.00"),
    ("0 on day 667, 26 on day 596, 30 on day 653, 49 on day 473", "s01_panel",
     "0 on day 667, 26 on day 596, 30 on day 653, 49 on day 473"),
    ("Promotions on 0.055 of item-days; a series-day on promotion sells 1.46 times",
     "s01_panel", "0.055 of item-days; a series-day on promotion sells 1.46 times"),
    ("Seasonal naive 1.109, 1.092, 1.083, 1.188", "s02_local",
     "seasonal naive 1.109 1.092 1.083 1.188"),
    ("Holt-Winters, each series, 0.902, 1.075, 0.836, 0.897", "s02_local",
     "Holt-Winters, each series 0.902 1.075 0.836 0.897"),
    ("450\\,000 fits", "s02_local", "450,000 fits"),
    ("155 series-origins without a score", "s02_local", "differ): 155"),
    ("LightGBM, all series: 0.880, 1.119, 0.799, 0.851", "s03_global_gbm",
     "LightGBM, all series 0.880 1.119 0.799 0.851"),
    ("$-0.022$ overall, every origin from $-0.028$ to $-0.017$", "s03_global_gbm",
     "-0.022, origins -0.028 to -0.017"),
    ("better on 0.46 of series-origins, $+0.044$", "s03_global_gbm",
     "better on 0.46 of series-origins, +0.044"),
    ("1 to 10: 0.60, $-0.037$", "s03_global_gbm", "better on 0.60 of series-origins, -0.037"),
    ("over 10: 0.60, $-0.046$", "s03_global_gbm", "better on 0.60 of series-origins, -0.046"),
    ("LightGBM with item and store: 0.846, 1.021, 0.784, 0.832", "s04_ids",
     "LightGBM + item and store 0.846 1.021 0.784 0.832"),
    ("$-0.034$, every origin from $-0.037$ to $-0.027$", "s04_ids",
     "-0.034, origins -0.037 to -0.027"),
    ("1\\,498 series", "s05_length", "origin 688, 1498 series"),
    ("$L$ = 49: seasonal naive 1.076, Holt-Winters 1.011, LightGBM 0.853, difference "
     "$-0.158$, plus or minus 0.016", "s05_length", "49 1.076 1.011 0.853 -0.158 +- 0.016"),
    ("56: 0.988 and 0.843", "s05_length", "56 1.076 0.988 0.843"),
    ("70: 0.961 and 0.829", "s05_length", "70 1.076 0.961 0.829"),
    ("91: 0.945 and 0.825", "s05_length", "91 1.076 0.945 0.825"),
    ("182: 0.917 and 0.832", "s05_length", "182 1.076 0.917 0.832"),
    ("364: 0.899 and 0.834, difference $-0.065$, plus or minus 0.010", "s05_length",
     "364 1.076 0.899 0.834 -0.065 +- 0.010"),
    ("The network, all series: 0.849, 1.025, 0.785, 0.837", "s06_mlp",
     "network, all series 0.849 1.025 0.785 0.837"),
    ("$+0.003$, origins from $-0.002$ to $+0.011$", "s06_mlp",
     "+0.003, origins -0.002 to +0.011"),
    ("units not scaled: 1.021, 1.736, 0.812, 0.860", "s06_mlp",
     "units not scaled 1.021 1.736 0.812 0.860"),
    ("(1\\,934 units sold)", "s07_new_item", "total sold (1934)"),
    ("seasonal naive 4.54, 0.99; mean of its first week 3.89, 0.99; Holt-Winters 4.14, 0.97; "
     "LightGBM 3.74, 0.93; with item and store 3.66, 0.87; whole-series scale 3.45, 0.94",
     "s07_new_item", "seasonal naive 4.54 0.99 mean of its first week 3.89 0.99 Holt-Winters, "
     "each series 4.14 0.97 LightGBM, all series 3.74 0.93 LightGBM + item and store 3.66 "
     "0.87 LightGBM, whole-series scale 3.45 0.94"),
    ("(2\\,142 sold): 4.72, 1.04; 4.19, 1.04; 4.34, 0.99; 3.98, 1.00; 3.78, 0.91; 3.74, 0.96",
     "s07_new_item", "total sold (2142) seasonal naive 4.72 1.04 mean of its first week 4.19 "
     "1.04 Holt-Winters, each series 4.34 0.99 LightGBM, all series 3.98 1.00 LightGBM + "
     "item and store 3.78 0.91 LightGBM, whole-series scale 3.74 0.96"),
    ("by the 91 days before each origin 0.880, by the whole series 0.874", "s07_new_item",
     "by the 91 days before each origin 0.880, by the whole series 0.874"),
    ("squared-error model 0.604, 0.765, 0.566, 0.532; 0.5 quantile 0.552, 0.750, 0.503, "
     "0.472; 0.9 quantile 0.893, 0.900, 0.894, 0.885", "s08_quantile",
     "squared-error model 0.604 0.765 0.566 0.532 0.5 quantile 0.552 0.750 0.503 0.472 "
     "0.9 quantile 0.893 0.900 0.894 0.885"),
    ("squared-error model 1.938 and 2.101; 0.5 quantile 1.933 and 2.391; 0.9 quantile 3.457 "
     "and 1.078", "s08_quantile", "squared-error model 1.938 2.101 0.5 quantile 1.933 2.391 "
     "0.9 quantile 3.457 1.078"),
    ("Days 667 and 669 sold 19 and 13, above the 0.9 quantile (9.6 and 12.8)", "s08_quantile", "667 19 4.8 9.6"),
    ("Days 667 and 669 sold 19 and 13", "s08_quantile", "669 13 6.1 12.8"),
    ("the 0.5 quantile 0.383, 0.276, 0.149, \\$8.856; the squared-error model 0.333, 0.236, "
     "0.189, \\$8.133; the 0.9 quantile 0.085, 0.053, 0.708, \\$7.874", "s09_stock",
     "the 0.5 quantile 0.383 0.276 0.149 8.856 the squared-error model 0.333 0.236 0.189 "
     "8.133 the 0.9 quantile 0.085 0.053 0.708 7.874"),
    ("0.50 \\$8.856, 0.60 \\$7.823, 0.70 \\$7.101, 0.75 \\$6.939, 0.80 \\$6.975, 0.90 "
     "\\$7.874, 0.95 \\$9.498", "s09_stock",
     "0.50 8.856 0.60 7.823 0.70 7.101 0.75 6.939 0.80 6.975 0.90 7.874 0.95 9.498"),
    ("345 series: 0.71 of forecast days sell nothing, 0.15 one, 0.15 two or more",
     "s10_intermittent", "0.71 of their forecast days sell nothing, 0.15 sell one, 0.15 "
     "sell two or more"),
    ("zero every day 0.745, 1.00; squared-error model 1.021, 0.68; 0.5 quantile 0.694, "
     "0.75; 0.9 quantile 1.654, 0.41", "s10_intermittent",
     "zero, every day 0.745 1.00 squared-error model 1.021 0.68 0.5 quantile 0.694 0.75 "
     "0.9 quantile 1.654 0.41"),
    ("1.82 units a day, demand met in full on 0.935 of days, 0.821 of units",
     "s10_intermittent", "1.82 units a day, demand met in full on 0.935 of days, 0.821 of "
     "units"),
    ("56 days, 282 to 4\\,761 requests a minute, 2 to 12 workers an hour", "s11_capacity",
     "56 days of requests a minute, generated: 282 to 4761; 2 to 12 workers an hour"),
    ("Exactly enough: 1\\,712 worker-hours", "s11_capacity", "1712 worker-hours, 0.000"),
    ("plus 10\\,\\% headroom: 1\\,814, 0.098", "s11_capacity",
     "+ 10% headroom 1814 worker-hours, 0.098"),
    ("plus 30\\,\\%: 2\\,106, 0.045", "s11_capacity", "+ 30% headroom 2106 worker-hours, 0.045"),
    ("plus 50\\,\\%: 2\\,409, 0.027", "s11_capacity", "+ 50% headroom 2409 worker-hours, 0.027"),
    ("0.9 quantile ratio: 2\\,023, 0.039", "s11_capacity",
     "0.9 quantile ratio 2023 worker-hours, 0.039"),
    ("0.95 quantile ratio: 2\\,098, 0.027", "s11_capacity",
     "0.95 quantile ratio 2098 worker-hours, 0.027"),
    ("in 2.7\\,\\% of hours", "s11_capacity", "2409 worker-hours, 0.027"),
    ("shortages on 8.5\\,\\% of days", "s09_stock", "the 0.9 quantile 0.085"),
    ("runs short on 38\\,\\% of days and loses 28\\,\\% of demand", "s09_stock",
     "the 0.5 quantile 0.383 0.276"),
    ("The 0.9 quantile holds 89.3\\,\\% of the days", "s08_quantile", "0.9 quantile 0.893"),
    ("meets the whole of a day's demand on 93.5\\,\\% of days", "s10_intermittent",
     "0.935 of days"),
    ("71\\,\\% of days", "s10_intermittent", "0.71 of their forecast days sell nothing"),
]

ARITHMETIC = [
    ("Fewer than a quarter of them sell more than ten units a day, and they make two "
     "thirds of the units; as many sell less than one",
     343 / 1500 < 0.25 and 0.6 < 0.686 < 0.7 and abs(345 - 343) < 5),
    ("the same grid of 60", 5 * 3 * 4 == 60),
    ("450\\,000 fits", 60 * 1500 * 5 == 450_000),
    ("Holt-Winters beats seasonal naive by a fifth", round(1 - 0.902 / 1.109, 2) == 0.19),
    ("Five model fits replace 450\\,000", True),
    ("4\\,\\% on the middle tier, 5\\,\\% on the top one",
     round(100 * 0.037 / 0.836) == 4 and round(100 * 0.046 / 0.897) == 5),
    ("fitted on eight days of rows per series", 49 - 41 == 8),
    ("within a third of a point", abs(0.849 - 0.846) <= 0.0034),
    ("4 to 5\\,\\% better than the week's own mean",
     round(100 * (1 - 3.74 / 3.89)) == 4 and round(100 * (1 - 3.98 / 4.19)) == 5),
    ("16 to 18\\,\\% better than copying the week",
     round(100 * (1 - 3.98 / 4.72)) == 16 and round(100 * (1 - 3.74 / 4.54)) == 18),
    ("forecasts 9 to 13\\,\\% too little", round(100 * (1 - 0.91)) == 9
     and round(100 * (1 - 0.87)) == 13),
    ("falls by 6 to 8\\,\\%", round(100 * (1 - 3.74 / 3.98)) == 6
     and round(100 * (1 - 3.45 / 3.74)) == 8),
    ("pinball loss at 0.9 is half the squared-error model's",
     round(1.078 / 2.101, 2) == 0.51),
    ("here it sits near the 0.6", abs(0.604 - 0.632) < 0.03),
    ("\\$8.86 a series-day, against \\$6.94", round(8.856, 2) == 8.86
     and round(6.939, 2) == 6.94),
    ("here 45\\,\\% before rounding", round(100 * (1 - 0.552)) == 45),
    ("the 0.8 is four cents dearer", round(100 * (6.975 - 6.939)) == 4),
    ("the 0.9 nearly a dollar", 0.9 < 7.874 - 6.939 < 1.0),
    ("seven units for every ten demanded", round(0.708, 1) == 0.7),
    ("beats the squared-error model by a quarter in MASE",
     0.25 < 1 - 0.745 / 1.021 < 0.3),
    ("stocks 1.8 units a day", round(1.82, 1) == 1.8),
    ("for 13\\,\\% fewer worker-hours", round(100 * (1 - 2098 / 2409)) == 13),
    ("the 0.9 quantile plan beats 30\\,\\% headroom on both counts",
     2023 < 2106 and 0.039 < 0.045),
    ("nearly 29 times over", 28.5 < 42840 / 1500 < 29),
    ("$3/(3+1) = 0.75$", 3 / (3 + 1) == 0.75),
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
    text = out("s05_length")
    length = rows("length.csv")
    assert [int(r["days"]) for r in length] == [49, 56, 70, 91, 182, 364]
    for r in length:
        assert f"{r['days']} {r['snaive']} {r['hw']} {r['gbm']}" in text
    new = rows("newitem.csv")
    assert [int(r["day"]) for r in new] == list(range(653, 674))
    quant = out("s08_quantile")
    for r in new:
        if int(r["day"]) >= 660:
            assert f"{r['day']} {r['sold']} {r['q50']} {r['q90']}" in quant
            assert r["snaive"] == new[(int(r["day"]) - 660) % 7]["sold"]  # day 653 on
        else:
            assert r["q90"] == "nan" and r["snaive"] == "nan"
    above = [int(r["day"]) for r in new if r["q90"] != "nan" and int(r["sold"]) > float(r["q90"])]
    forecast = [r for r in new if r["q90"] != "nan"]
    assert above == [667, 669] and len(forecast) == 14 and round(0.1 * len(forecast), 1) == 1.4
    assert "two of the 14 forecast days, where one day in ten would give 1.4" in TEX
    stock = out("s09_stock")
    for r in rows("cost.csv"):
        assert f"{r['level']} {r['cost']}" in stock
