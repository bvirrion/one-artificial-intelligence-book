"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output; then the arithmetic the prose does on them, and the figures'
data against the outputs."""
import csv
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/23-causal-inference.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/23-causal-inference"

CLAIMS = [
    ("40 markets, 19 opted in; promotion from week 30", "s01_promotion",
     "40 markets, 19 opted in; weeks 0-51, promotion from week 30"),
    ("median size 1\\,874, past growth $+0.179$ a year", "s01_promotion",
     "size  1,874, past growth +0.179 a year"),
    ("2\\,439 before, 2\\,723 after, $+0.116$", "s01_promotion",
     "2,439 before,  2,723 after: +0.116"),
    ("size 1\\,876, past growth $+0.072$", "s01_promotion",
     "size  1,876, past growth +0.072 a year"),
    ("2\\,030 before, 1\\,966 after, $-0.032$", "s01_promotion",
     "2,030 before,  1,966 after: -0.032"),
    ("Their orders rose 11.6\\,\\% and the others' fell 3.2\\,\\%", "s01_promotion",
     "after: +0.116"),
    ("opted-in markets $+0.3292$ in log orders, interval $[+0.0981, +0.5603]$",
     "s02_naive", "naive, after the start: +0.3292 [+0.0981, +0.5603]"),
    ("Growth: $+0.1372$ $[+0.1165, +0.1567]$", "s02_naive",
     "naive, growth         : +0.1372 [+0.1165, +0.1567]"),
    ("The true effect on the opted-in markets is $+0.0800$ in log orders, 8.3\\,\\% more "
     "orders", "s03_truth", "+0.0800 in log orders, +0.083 in orders"),
    ("selection bias is $+0.0572$", "s03_truth", "growth comparison +0.0572"),
    ("adjusted $+0.0873$ $[+0.0747, +0.0992]$", "s04_adjust",
     "adjusted       : +0.0873 [+0.0747, +0.0992]"),
    ("Opted in: propensities 0.088 to 0.973, 19 markets weigh like 8.5", "s05_propensity",
     "opted in: propensity 0.088 to 0.973; 19 markets weigh like 8.5"),
    ("Others: 0.006 to 0.923, 21 weigh like 8.0", "s05_propensity",
     "others  : propensity 0.006 to 0.923; 21 markets weigh like 8.0"),
    ("Weighted $+0.0839$ $[+0.0637, +0.1327]$", "s05_propensity",
     "weighted       : +0.0839 [+0.0637, +0.1327]"),
    ("The gap is $-0.049$ in weeks 0 and 1", "s06_event", "weeks  0- 9 -0.049 -0.049"),
    ("jumps to $+0.082$ in week 30", "s06_event", "weeks 30-39 +0.082"),
    ("$+0.126$ in week 51", "s06_event", "weeks 50-51 +0.139 +0.126"),
    ("Before the start the gap grows $+0.098$ a year", "s06_event",
     "before the start the gap grows +0.098 a year"),
    ("the mean gap after $+0.1100$", "s06_event", "mean gap after +0.1100"),
    ("own trends $+0.0880$ $[+0.0769, +0.0994]$", "s07_trends",
     "own trends     : +0.0880 [+0.0769, +0.0994]"),
    ("Selection 0 (a coin flip): $-0.0035$, $+0.0001$, $+0.0000$, $+0.0006$",
     "s08_selection", "0.0        -0.0035   +0.0001   +0.0000   +0.0006"),
    ("Selection 1: $+0.0468$, $+0.0045$, $+0.0146$, $-0.0012$", "s08_selection",
     "1.0        +0.0468   +0.0045   +0.0146   -0.0012"),
    ("Selection 2: $+0.0562$, $+0.0067$, $+0.0285$, $-0.0010$", "s08_selection",
     "2.0        +0.0562   +0.0067   +0.0285   -0.0010"),
    ("Growth $+0.2543$, from $+0.2336$ to $+0.2738$", "s09_accelerating",
     "growth     : +0.2543 [+0.2336, +0.2738]"),
    ("adjusted $+0.2044$, from $+0.1918$ to $+0.2163$", "s09_accelerating",
     "adjusted   : +0.2044 [+0.1918, +0.2163]"),
    ("weighted $+0.2009$, from $+0.1808$ to $+0.2498$", "s09_accelerating",
     "weighted   : +0.2009 [+0.1808, +0.2498]"),
    ("own trends $+0.1559$, from $+0.1448$ to $+0.1673$", "s09_accelerating",
     "own trends : +0.1559 [+0.1448, +0.1673]"),
    ("$+0.080$ a year in weeks 0 to 17 and $+0.381$ in weeks 18 to 29",
     "s09_accelerating", "+0.080 a year in weeks 0-17, +0.381 in weeks 18-29"),
    ("Nudged: 9\\,990 users, 0.440 use the feature, spend 31.65", "s10_nudge",
     "9,990 users, 0.440 use the feature, spend  31.65"),
    ("Not nudged: 10\\,010, 0.227, 31.02", "s10_nudge",
     "10,010 users, 0.227 use the feature, spend  31.02"),
    ("Feature users spend 38.40, non-users 27.80", "s10_nudge", "spend  38.40"),
    ("Feature users spend 38.40, non-users 27.80", "s10_nudge", "spend  27.80"),
    ("users spend $+10.60$ more", "s10_nudge", "users spend +10.60 more"),
    ("raises use by $+0.213$ and spend by $+0.629$; first-stage $F$ 1\\,074",
     "s11_wald", "raises use by +0.213 and spend by +0.629; first-stage F 1074"),
    ("Wald estimate $+2.95$ $[+1.19, +4.55]$; naive $+10.60$; truth $+4.00$",
     "s11_wald", "Wald estimate +2.95 [+1.19, +4.55]; naive +10.60; truth +4.00"),
    ("Push 1.2: seed 0, Wald $+2.95$ $[+1.27, +4.64]$", "s12_weak",
     "push 1.2: seed 0, Wald +2.95 [+1.27, +4.64]"),
    ("first-stage $F$ 1\\,131 at the median, estimates from $+1.43$ to $+5.81$, median "
     "$+3.82$, intervals hold the truth 0.94", "s12_weak",
     "first-stage F 1131 at the median; Wald from +1.43 to +5.81, median +3.82"),
    ("Push 0.1: seed 0, $-17.51$ $[-63.91, +28.89]$", "s12_weak",
     "push 0.1: seed 0, Wald -17.51 [-63.91, +28.89]"),
    ("$F$ 7 at the median, estimates from $-75.66$ to $+36.40$, median $+1.79$; "
     "intervals hold the truth 0.99", "s12_weak",
     "first-stage F 7 at the median; Wald from -75.66 to +36.40, median +1.79"),
]

ARITHMETIC = [
    ("about 18\\,\\% a year against 7\\,\\%", round(100 * 0.179) == 18
     and round(100 * 0.072) == 7),
    ("the opted-in markets sell 39\\,\\% more than the others; in growth, 14.7\\,\\% more",
     round(100 * (math.exp(0.3292) - 1)) == 39
     and round(100 * (math.exp(0.1372) - 1), 1) == 14.7),
    ("which grows as the measurement worsens", True),
    ("The noise leaves a small bias, $+0.007$", round(0.0873 - 0.08, 3) == 0.007),
    ("with an interval nearly three times as wide as adjustment's",
     2.6 < (0.1327 - 0.0637) / (0.0992 - 0.0747) < 3),
    ("an untreated market with a propensity of 0.923 counts 13 times",
     round(1 / (1 - 0.923)) == 13),
    ("the estimate moves to $+0.099$", True),
    ("about 0.05, the bias of", 0.04 < 0.098 * 0.5 < 0.06),
    ("A difference in differences of $+0.137$, with an interval from 0.117 to 0.157",
     True),
    ("the growth comparison's error rises to 0.056, and weighting's to 0.029", True),
    ("Adjustment keeps an error of about 0.005", 0.004 <= 0.0045 <= 0.0067),
    ("stay within 0.002 of the truth", max(0.0006, 0.0001, 0.0012, 0.0008, 0.0010) < 0.002),
    ("by one to two times the effect", 0.9 < (0.1559 - 0.08) / 0.08 < 1
     and 2 < (0.2543 - 0.08) / 0.08 < 2.25),
    ("would quote an effect of 17 to 29\\,\\%",
     round(100 * (math.exp(0.1559) - 1)) == 17 and round(100 * (math.exp(0.2543) - 1)) == 29),
    ("through 21 more users in a hundred", round(100 * 0.213) == 21),
    ("doubled the use of the feature", 1.9 < 0.440 / 0.227 < 2),
    ("only a fifth of the users", round(1 / 0.213) == 5),
    ("about 1.6 points in a hundred", True),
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
    weekly = rows("weekly.csv")
    assert len(weekly) == 52
    for col, before, after in (("opted", 2_439, 2_723), ("others", 2_030, 1_966)):
        pre = [float(r[col]) for r in weekly[:30]]
        post = [float(r[col]) for r in weekly[30:]]
        assert round(sum(pre) / 30) == before and round(sum(post) / 22) == after
    event = rows("event.csv")
    assert len(event) == 52 and event[29]["gap"] == "0.0" and event[0]["gap"] == "-0.049"
    assert event[0]["gap_acc"] == "-0.112" and event[51]["gap"] == "0.126"
    bias = rows("bias.csv")
    assert [r["selection"] for r in bias] == ["0.0", "0.5", "1.0", "1.5", "2.0"]
    assert bias[2]["growth"] == "+0.0468" and bias[4]["weighted"] == "+0.0285"


def test_promo_matches_the_steps_on_the_captured_world():
    sys.path.insert(0, str(HERE / "steps"))
    import promo
    m = promo.prepare(promo.load(seed=0))
    assert f"{promo.naive_change(m):+.4f}" == "+0.1372"
    assert f"{promo.adjusted(m):+.4f}" == "+0.0873"
    assert f"{promo.weighted(m):+.4f}" == "+0.0839"
    assert f"{promo.trend_change(m):+.4f}" == "+0.0880"
