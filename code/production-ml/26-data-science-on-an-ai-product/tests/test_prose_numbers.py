"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output (both with their whitespace collapsed); then the arithmetic the
prose does on them, and the figures' data against the outputs."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/26-data-science-on-an-ai-product.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/production-ml/26-data-science-on-an-ai-product"


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split())


CLAIMS = [
    ("rises from 0.610 to 0.668", "s06_experiment", "thumbs up per rated reply 0.610 0.668"),
    ("from 1.17 replies to 1.11", "s06_experiment", "messages per conversation 1.169 1.109"),
    ("falls from 0.909 to 0.860", "s06_experiment", "conversations solved 0.909 0.860"),
    ("echo 0.86 and 0.81, first\\_letter 0.98 and 0.98, last\\_word 0.61 and 0.54, plural "
     "0.71 and 0.67, add 0.86 and 0.82, compare 1.00 and 1.00", "s01_product",
     "echo 0.86 0.81 0.25 0.10 first_letter 0.98 0.98 0.30 0.05 last_word 0.61 0.54 0.05 "
     "0.30 plural 0.71 0.67 0.05 0.25 add 0.86 0.82 0.05 0.25 compare 1.00 1.00 0.30 0.05"),
    ("0.918 of shoppers' problems with the old version and 0.898 with the new; 0.761 and "
     "0.715", "s01_product", "shoppers: a first reply solves 0.918 with the old version, "
     "0.898 with the new sellers: a first reply solves 0.761 with the old version, 0.715"),
    ("Week 0: 6\\,165 active users, 1.91 conversations each, 1.19 replies per conversation, "
     "0.905 solved, 0.593 thumbs up, 6\\,165 sign-ups", "s02_usage",
     "0 6165 1.91 1.19 0.905 0.593 6165"),
    ("Week 1: 5\\,653 active users and 2\\,970 sign-ups", "s02_usage",
     "1 5653 2.20 1.17 0.905 0.605 2970"),
    ("Week 7: 11\\,816 active users, 2.25 conversations each, 1.17 replies, 0.911 solved, "
     "0.613 thumbs up, 3\\,140 sign-ups", "s02_usage", "7 11816 2.25 1.17 0.911 0.613 3140"),
    ("Week 0, 6\\,165 users: 1.00, 0.44, 0.39, 0.33, 0.30", "s03_cohorts",
     "week 0 6165 1.00 0.44 0.39 0.33 0.30"),
    ("Week 1, 2\\,970: 1.00, 0.52, 0.47, 0.41, 0.38", "s03_cohorts",
     "week 1 2970 1.00 0.52 0.47 0.41 0.38"),
    ("Week 2: 1.00, 0.51, 0.45, 0.39, 0.37", "s03_cohorts", "1.00 0.51 0.45 0.39 0.37"),
    ("Week 3: 1.00, 0.53, 0.47, 0.41, 0.36", "s03_cohorts", "1.00 0.53 0.47 0.41 0.36"),
    ("Mean of weeks 1 to 3: 1.00, 0.52, 0.46, 0.40, 0.37", "s03_cohorts",
     "weeks 1-3 mean 1.00 0.52 0.46 0.40 0.37"),
    ("3\\,074 of 6\\,165 sign-ups came only to look", "s03_cohorts",
     "3074 of 6165 sign-ups came only to look"),
    ("Week 7: 26\\,536 conversations, 0.911 solved", "s04_quality",
     "week 7: 26536 conversations, solved 0.911"),
    ("200, 0.880 plus or minus 0.045; 1\\,000, 0.910 plus or minus 0.018; 5\\,000, 0.912 "
     "plus or minus 0.008", "s04_quality", "200: solved 0.880 +- 0.045 uniform sample of "
     "1000: solved 0.910 +- 0.018 uniform sample of 5000: solved 0.912 +- 0.008"),
    ("The 8\\,108 conversations a customer rated: 0.880 solved, 1.32 replies each against "
     "1.17 for all", "s04_quality", "the 8108 conversations a customer rated: solved 0.880; "
     "replies 1.32 each, against 1.17 for all"),
    ("echo 0.923 and 0.630; first\\_letter 0.992 and 0.731; last\\_word 0.736 and 0.448; "
     "plural 0.808 and 0.513; add 0.918 and 0.619; compare 1.000 and 0.724", "s04_quality",
     "echo 0.923 0.630 first_letter 0.992 0.731 last_word 0.736 0.448 plural 0.808 0.513 "
     "add 0.918 0.619 compare 1.000 0.724"),
    ("12\\,325 users rated 31\\,367 replies; thumbs up 0.617; ratings per user: median 2, "
     "99th percentile 13", "s05_ratio", "12325 users rated 31367 replies; thumbs up 0.617; "
     "ratings per user: median 2, 99th percentile 13"),
    ("replies as independent 29, users as independent (delta method) 7", "s05_ratio",
     "replies as independent 29, users as independent (delta method) 7"),
    ("standard error 0.0055 by replies, 0.0069 by the delta method, 1.26 times", "s05_ratio",
     "standard error 0.0055 by replies, 0.0069 by the delta method (1.26 times)"),
    ("28\\,626 users: 14\\,394 old, 14\\,232 new; sample-ratio $p$ = 0.34", "s06_experiment",
     "28626 users in the test: 14394 old, 14232 new; sample-ratio p = 0.34"),
    ("thumbs up per rated reply 0.610, 0.668, $+0.059$ [$+0.046$, $+0.071$]",
     "s06_experiment", "0.610 0.668 +0.059 [+0.046, +0.071]"),
    ("messages per conversation 1.169, 1.109, $-0.060$ [$-0.066$, $-0.054$]",
     "s06_experiment", "1.169 1.109 -0.060 [-0.066, -0.054]"),
    ("share of conversations solved 0.909, 0.860, $-0.050$ [$-0.054$, $-0.045$]",
     "s06_experiment", "0.909 0.860 -0.050 [-0.054, -0.045]"),
    ("conversations per user 4.135, 4.437, $+0.303$ [$+0.188$, $+0.417$]",
     "s06_experiment", "4.135 4.437 +0.303 [+0.188, +0.417]"),
    ("problems solved per user 3.759, 3.815, $+0.055$ [$-0.049$, $+0.160$]",
     "s06_experiment", "3.759 3.815 +0.055 [-0.049, +0.160]"),
    ("Everything: $+0.059$, $-0.050$, $+0.055$", "s07_divergence",
     "everything (the test) +0.059 -0.050 +0.055"),
    ("Only the solve rates: $-0.015$, $-0.023$, $-0.142$", "s07_divergence",
     "only the solve rates -0.015 -0.023 -0.142"),
    ("Only the tone's thumbs: $+0.045$, $-0.003$, $-0.021$", "s07_divergence",
     "only the warm tone: thumbs +0.045 -0.003 -0.021"),
    ("Only giving up after a warm reply: $+0.035$, $-0.024$, $-0.155$", "s07_divergence",
     "only the tone: giving up after it +0.035 -0.024 -0.155"),
    ("Only coming back: $+0.003$, $-0.002$, $+0.323$", "s07_divergence",
     "only the tone: coming back +0.003 -0.002 +0.323"),
    ("week 1 $+0.084$ [$+0.062$, $+0.106$] and $-0.051$", "s08_novelty",
     "1 +0.084 [+0.062, +0.106] -0.051"),
    ("week 2 $+0.052$ and $-0.053$", "s08_novelty", "2 +0.052 [+0.031, +0.073] -0.053"),
    ("week 3 $+0.053$ and $-0.048$", "s08_novelty", "3 +0.053 [+0.032, +0.074] -0.048"),
    ("week 4 $+0.049$ [$+0.028$, $+0.069$] and $-0.047$", "s08_novelty",
     "4 +0.049 [+0.028, +0.069] -0.047"),
    ("none 0.697, 1 0.674, 2--3 0.669, 4--7 0.648, 8 or more 0.657", "s08_novelty",
     "none 0.697 (12733 conversations) 1 0.674 (9303 conversations) 2-3 0.669 (13359 "
     "conversations) 4-7 0.648 (14534 conversations) 8 or more 0.657"),
    ("Shoppers, 17\\,589 users: thumbs up 0.657 to 0.717, $+0.060$; share solved 0.949 to "
     "0.918, $-0.030$; conversations per user $+0.306$; problems solved per user 4.066 to "
     "4.218, $+0.152$ [$+0.008$, $+0.295$]", "s09_segments",
     "shoppers (17589 users) thumbs up per rated reply 0.657 -> 0.717 +0.060 [+0.045, "
     "+0.075] share solved 0.949 -> 0.918 -0.030 [-0.034, -0.027] conversations per user "
     "4.286 -> 4.593 +0.306 [+0.154, +0.458] problems solved per user 4.066 -> 4.218 "
     "+0.152 [+0.008, +0.295]"),
    ("Sellers, 11\\,037 users: thumbs up $+0.058$; share solved 0.838 to 0.761, $-0.077$ "
     "[$-0.085$, $-0.070$]; conversations per user $+0.312$; problems solved per user "
     "3.255 to 3.192, $-0.062$ [$-0.205$, $+0.080$]", "s09_segments",
     "sellers (11037 users) thumbs up per rated reply 0.536 -> 0.594 +0.058 [+0.039, "
     "+0.077] share solved 0.838 -> 0.761 -0.077 [-0.085, -0.070] conversations per user "
     "3.885 -> 4.197 +0.312 [+0.140, +0.485] problems solved per user 3.255 -> 3.192 "
     "-0.062 [-0.205, +0.080]"),
    ("Goal $+0.055$ [$-0.049$, $+0.160$]: not met", "s10_decision",
     "goal +0.055 [-0.049, +0.160]: not met"),
    ("Guardrail $-0.050$ [$-0.054$, $-0.045$]: broken", "s10_decision",
     "guardrail -0.050 [-0.054, -0.045]: broken"),
    ("Decision: do not ship (thumbs up $+0.059$", "s10_decision",
     "decision: do not ship (thumbs up +0.059"),
    ("$\\rho$ = 1.0: 0.000, 0.009, 0.000; 0.9: 0.138, 0.040, 0.144; 0.7: 0.250, 0.155, "
     "0.253; 0.5: 0.335, 0.244, 0.333; 0.3: 0.397, 0.337, 0.403; 0.0: 0.496, 0.511, 0.500; "
     "$-0.3$: 0.599, 0.652, 0.597", "s11_portfolio",
     "+1.0 0.000 0.009 0.000 +0.9 0.138 0.040 0.144 +0.7 0.250 0.155 0.253 +0.5 0.335 "
     "0.244 0.333 +0.3 0.397 0.337 0.403 +0.0 0.496 0.511 0.500 -0.3 0.599 0.652 0.597"),
    ("in 29, 14.5\\,\\% of them", "s05_ratio", "replies as independent 29"),
    ("from 0.448 on the hardest to 0.731 on the easiest", "s04_quality",
     "last_word 0.736 0.448"),
    ("The proxy's effect is 8.4 points in the first week", "s08_novelty", "1 +0.084"),
    ("with an interval from 6.2 to 10.6; after four weeks the weekly effect is 4.9",
     "s08_novelty", "1 +0.084 [+0.062, +0.106]"),
    ("0.697 for a first meeting and 0.648 to 0.657 after four", "s08_novelty",
     "4-7 0.648"),
]

ARITHMETIC = [
    ("at first by 0.10 and later by 0.03", round(0.10 * 0.3, 2) == 0.03),
    ("grow by about a thousand a week", all(750 < d < 1300 for d in (
        6903 - 5653, 8002 - 6903, 9234 - 8002, 10174 - 9234, 10972 - 10174,
        11816 - 10972))),
    ("twice the usual sign-ups", 1.9 < 6165 / 3050 < 2.1),
    ("the gap stays at seven or eight points", all(round(100 * (b - a)) in (7, 8) for a, b in (
        (0.44, 0.52), (0.39, 0.46), (0.33, 0.40), (0.30, 0.37)))),
    ("about 0.37 of a cohort is still active after four weeks", True),
    ("within two points; five thousand, within one", 0.018 < 0.02 and 0.008 < 0.01),
    ("the rated ones are three points worse", round(100 * (0.911 - 0.880)) == 3),
    ("about three times the rate a 5\\,\\% test promises", round(29 / 200 / 0.05, 1) == 2.9),
    ("within the noise of 10", abs(7 - 10) < 2 * math.sqrt(200 * 0.05 * 0.95)),
    ("Thumbs are up six points", round(100 * 0.059) == 6),
    ("the share solved is down five points", round(100 * 0.050) == 5),
    ("by 3.5 points with no change", round(100 * 0.035, 1) == 3.5),
    ("overstated the proxy by more than half", 0.084 / 0.049 > 1.5),
    ("falls by three points for shoppers and eight for sellers",
     round(100 * 0.030) == 3 and round(100 * 0.077) == 8),
    ("ships a losing change one time in four", round(0.250, 2) == 0.25),
    ("cuts that to one in six", round(1 / 0.155) == 6),
    ("At $\\rho = 0.5$ a third", round(0.335, 1) == round(1 / 3, 1)),
    ("Five points fewer conversations end with the problem solved", round(100 * 0.050) == 5),
    ("about five points every week", all(4.5 <= x <= 5.5 for x in (5.1, 5.3, 4.8, 4.7))),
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
    cohorts = out("s03_cohorts")
    ret = rows("retention.csv")
    for c in range(4):
        assert f"week {c} " in cohorts
        assert " ".join(r[f"c{c}"] for r in ret) in cohorts
    novelty = out("s08_novelty")
    for r in rows("weekly.csv"):
        assert (f"{r['week']} {r['thumbs']} [{r['tlo']}, {r['thi']}] {r['solved']} "
                f"[{r['slo']}, {r['shi']}]") in novelty
    portfolio = out("s11_portfolio")
    for r in rows("portfolio.csv"):
        assert f"{r['rho']} {r['any']} {r['significant']} {r['formula']}" in portfolio
        rho = float(r["rho"])
        assert abs(math.acos(rho) / math.pi - float(r["formula"])) < 0.0006
