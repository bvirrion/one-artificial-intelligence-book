"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output; then the arithmetic the prose does on them, and the figures'
data against the outputs."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/22-a-b-tests.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/22-a-b-tests"

CLAIMS = [
    ("100\\,000 users, 0.050 of them bots, 584\\,016 sessions in 14 days", "s01_users",
     "100,000 users, 0.050 of them bots; 584,016 sessions in 14 days"),
    ("People: 4.22 sessions, conversion 0.1487, revenue \\$12.29 a user", "s01_users",
     "people sessions   4.22, converted 0.1487, revenue $ 12.29 a user"),
    ("Bots: 36.70 sessions, no orders", "s01_users",
     "bots   sessions  36.70, converted 0.0000"),
    ("fall from 12\\,965 on day 1 to 3\\,654 on day 14", "s01_users",
     "new users by day: 12,965 10,834"),
    ("0.152 of users spent in the 28 days before", "s01_users",
     "users who spent in the 28 days before: 0.152"),
    ("Control 49\\,932, treatment 50\\,068, chi-square 0.185, $p = 0.667$", "s02_assign",
     "control 49,932, treatment 50,068: chi-square 0.185, p = 0.667"),
    ("with another experiment's salt, 0.500 do", "s02_assign",
     "another experiment's salt: 0.500"),
    ("Spend before: 23.289 in control, 22.403 in treatment", "s02_assign",
     "spend before control  23.289, treatment  22.403"),
    ("bots 0.051 and 0.049", "s02_assign", "bots         control   0.051, treatment   0.049"),
    ("arrival day 5.073 and 5.075", "s02_assign",
     "arrival day  control   5.073, treatment   5.075"),
    ("conversion 0.010, 0.044, 0.092; revenue 0.009, 0.044, 0.112", "s03_aa",
     "converted                      0.010   0.044   0.092"),
    ("conversion 0.010, 0.044, 0.092; revenue 0.009, 0.044, 0.112", "s03_aa",
     "revenue                        0.009   0.044   0.112"),
    ("bring 0.097, 0.380 and 0.954 of the revenue", "s04_revenue",
     "0.1 %, 1 % and 10 % of users: 0.097, 0.380, 0.954"),
    ("Conversion: mean 0.1413, standard deviation 0.348, 2.47 times the mean",
     "s04_revenue", "converted: mean 0.1413, sd 0.348, 2.47 times the mean"),
    ("lift $-0.0050 \\pm 0.0304$; a 1\\,\\% lift needs 954\\,297 users an arm",
     "s04_revenue", "lift -0.0050 +/- 0.0304; a 1 % lift needs 954,297 users an arm"),
    ("Revenue: mean 11.6722, standard deviation 58.889, 5.05 times the mean",
     "s04_revenue", "revenue: mean 11.6722, sd 58.889, 5.05 times the mean"),
    ("lift $-0.0589 \\pm 0.0589$; a 1\\,\\% lift needs 3\\,995\\,757 users an arm",
     "s04_revenue", "lift -0.0589 +/- 0.0589; a 1 % lift needs 3,995,757 users an arm"),
    ("naive standard error is 0.000349 and its clustered one 0.000549", "s05_unit",
     "naive se 0.000349, clustered se 0.000549"),
    ("$p < 0.05$ in 0.199 with sessions as independent units, and in 0.046 clustered",
     "s05_unit", "sessions as independent  A/A tests with p below 0.05: 0.199"),
    ("$p < 0.05$ in 0.199 with sessions as independent units, and in 0.046 clustered",
     "s05_unit", "clustered by user        A/A tests with p below 0.05: 0.046"),
    ("one look on day 14, 0.044; days 7 and 14, 0.076; every other day, 0.148; every "
     "day, 0.207", "s06_peeking", "every day        14 looks                      0.207"),
    ("0.192, 0.145, 0.339, 0.069, 0.062, 0.036 on day 6", "s06_peeking",
     "p by day: 0.192 0.145 0.339 0.069 0.062 0.036 0.120"),
    ("0.072 and 0.105 on day 14", "s06_peeking", "0.122 0.105"),
    ("fourteen 0.207 and 0.015", "s07_sequential",
     "every day        14 looks         0.207        0.015"),
    ("power 0.885 for one look on day 14, 0.935 for naive daily looks, 0.555 for the "
     "sequential test, which stops on day 13 at the median", "s07_sequential",
     "power of one look on day 14 0.885; naive daily looks 0.935"),
    ("which stops on day 13 at the median", "s07_sequential",
     "sequential, daily looks 0.555, stopped on day 13 at the median"),
    ("control 46\\,890, treatment 49\\,611, 5.8\\,\\% more; chi-square 76.7, "
     "$p = 2.0 \\times 10^{-18}$", "s08_srm",
     "control 46,890, treatment 49,611 (+0.058); chi-square 76.7, p = 2.0e-18"),
    ("The true lift in conversion is +0.0384", "s09_srm_effect", "lift +0.0384"),
    ("people only +0.0303 [$-0.0007$, +0.0614]", "s09_srm_effect",
     "+0.0303  [-0.0007, +0.0614]  0.0552"),
    ("everyone, no filter +0.0330 [+0.0017, +0.0642]", "s09_srm_effect",
     "+0.0330  [+0.0017, +0.0642]  0.0386"),
    ("filter working +0.0286 [$-0.0025$, +0.0597]", "s09_srm_effect",
     "+0.0286  [-0.0025, +0.0597]  0.0718"),
    ("$-0.0221$ [$-0.0517$, +0.0076], $p = 0.1443$", "s09_srm_effect",
     "-0.0221  [-0.0517, +0.0076]  0.1443"),
    ("Revenue correlates 0.452 with the spend before; CUPED keeps 0.796 of the "
     "variance", "s10_cuped", "spend before: 0.452; variance kept 0.796"),
    ("Revenue lift $-0.0066$ [$-0.0683$, +0.0551]", "s10_cuped",
     "lift -0.0066 [-0.0683, +0.0551]"),
    ("CUPED revenue +0.0056 [$-0.0501$, +0.0613]", "s10_cuped",
     "lift +0.0056 [-0.0501, +0.0613]"),
    ("needs 3\\,939\\,559 users an arm, or 3\\,136\\,357 with CUPED", "s10_cuped",
     "1 % needs 3,939,559 an arm"),
    ("needs 3\\,939\\,559 users an arm, or 3\\,136\\,357 with CUPED", "s10_cuped",
     "1 % needs 3,136,357 an arm"),
    ("1\\,000 A/A tests on CUPED revenue: 0.055 below 0.05", "s10_cuped",
     "p < 0.05 in 0.055"),
    ("conversion +0.0550 [+0.0233, +0.0867]; latency +120.5\\,ms; refunds +0.721 "
     "[+0.529, +0.913]", "s11_guardrails", "refunds: +0.721 [+0.529, +0.913]"),
    ("conversion +0.0550 [+0.0233, +0.0867]", "s11_guardrails",
     "lift +0.0550 [+0.0233, +0.0867]"),
    ("latency +120.5\\,ms", "s11_guardrails", "latency: +120.5 ms"),
    ("Lighter page: conversion +0.0330 [+0.0017, +0.0642]; latency $-19.5$\\,ms; "
     "refunds +0.090 [$-0.043$, +0.224]", "s11_guardrails",
     "refunds: +0.090 [-0.043, +0.224]"),
    ("latency $-19.5$\\,ms", "s11_guardrails", "latency: -19.5 ms"),
    ("a 5\\,\\% lift in conversion needs 35\\,950 users an arm at power 0.8", "s12_report",
     "a 5 % lift in conversion needs 35,950 users an arm at power 0.8"),
    ("46\\,890 and 47\\,168 users after the filter, SRM $p = 0.365$, pass", "s12_report",
     "46,890 and 47,168 users after the filter; SRM p = 0.365 (pass)"),
    ("conversion +0.0286 [$-0.0025$, +0.0597]; latency $-19.6$\\,ms; refunds +0.080 "
     "[$-0.053$, +0.212]", "s12_report", "refunds: +0.080 [-0.053, +0.212]"),
    ("latency $-19.6$\\,ms", "s12_report", "latency: -19.6 ms"),
    ("do not ship: no win, refunds", "s12_report", "DO NOT SHIP: no win, refunds"),
]

ARITHMETIC = [
    ("15\\,\\% of people convert", round(100 * 0.1487) == 15),
    ("nearly a third of the sessions",
     0.30 < 5_000 * 36.70 / 584_016 < 1 / 3),
    ("The pre-period spend differs by 4\\,\\% between arms",
     round(100 * (23.289 / 22.403 - 1)) == 4),
    ("4.4\\,\\% of A/A tests have $p < 0.05$, within the noise of 1\\,000 tests",
     abs(0.044 - 0.05) < 2 * math.sqrt(0.05 * 0.95 / 1_000)),
    ("A hundred users bring a tenth of the revenue", round(0.001 * 100_000) == 100),
    ("five times its mean, against two and a half for conversion", True),
    ("four times as many as for conversion, and eighty times this test's 50\\,000",
     round(3_995_757 / 954_297) == 4 and round(3_995_757 / 50_000) == 80),
    ("the 95\\,\\% interval of a revenue lift is $\\pm 5.9$ points",
     round(100 * 0.0589, 1) == 5.9),
    ("the naive standard error is 0.64 times the true one",
     round(0.000349 / 0.000549, 2) == 0.64),
    ("which restores 4.6\\,\\%", round(100 * 0.046, 1) == 4.6),
    ("20.7\\,\\% declare a winner; with one look on day 14, 4.4\\,\\%", True),
    ("7.6\\,\\% with two, 14.8\\,\\% with seven", True),
    ("1.5\\,\\% of A/A tests stopped, under every schedule", True),
    ("The control arm is 5.5\\,\\% smaller than the treatment arm",
     round(100 * (1 - 46_890 / 49_611), 1) == 5.5),
    ("raises conversion by 3.8\\,\\%, and the experiment reports $-2.2\\,\\%$",
     round(100 * 0.0384, 1) == 3.8 and round(100 * 0.0221, 1) == 2.2),
    ("here they differ by 2\\,721", 49_611 - 46_890 == 2_721),
    ("chance moves the arms apart by a few hundred",
     200 < 2 * math.sqrt(100_000 / 4) < 400),
    ("CUPED keeps 79.6\\,\\% of the variance, exactly $1 - \\rho^2$",
     round(1 - 0.452**2, 3) == 0.796),
    ("800\\,000 an arm at a 1\\,\\% lift", round((3_939_559 - 3_136_357), -5) == 800_000),
    ("Its A/A tests stay calibrated, 5.5\\,\\%", True),
    ("pulled the plain lift down to $-0.7\\,\\%$; adjusted, it is $+0.6\\,\\%$",
     round(100 * 0.0066, 1) == 0.7 and round(100 * 0.0056, 1) == 0.6),
    ("85\\,\\% of users spent nothing in the 28 days before", round(100 * (1 - 0.152)) == 85),
    ("wins conversion by 5.5\\,\\%", round(100 * 0.0550, 1) == 5.5),
    ("its refunds rise by 72\\,\\%", round(100 * 0.721) == 72),
    ("the estimate is 9\\,\\% and its interval reaches 22\\,\\%",
     round(100 * 0.090) == 9 and round(100 * 0.224) == 22),
    ("the estimate, 2.9\\,\\%, is not significant", round(100 * 0.0286, 1) == 2.9),
    ("about 100\\,000 users an arm", round(35_950 * (5 / 3) ** 2, -4) == 100_000),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    p = [r["p"] for r in rows("running_p.csv")]
    line = (OUT / "s06_peeking.txt").read_text(encoding="utf8")
    assert " ".join(p) in line and len(p) == 14 and min(p) == "0.036"
    looks = rows("looks.csv")
    assert [r["looks"] for r in looks] == ["1", "2", "7", "14"]
    assert [r["naive"] for r in looks] == ["0.044", "0.076", "0.148", "0.207"]
    assert {r["sequential"] for r in looks} == {"0.015"}
    users = rows("users.csv")
    assert users[0]["plain"] == "3939559" and users[0]["cuped"] == "3136357"
    for r in users:
        k = int(r["lift_percent"])
        assert abs(int(r["plain"]) - 3_939_559 / k**2) <= 1
    near = [math.sqrt(3_939_559 / 50_000), math.sqrt(3_136_357 / 50_000)]
    assert round(near[0]) == 9 and round(near[1]) == 8
