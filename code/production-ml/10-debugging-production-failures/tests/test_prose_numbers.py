"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/10-debugging-production-failures.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/10-debugging-production-failures"

CLAIMS = [
    ("The block rate went from 1.58\\,\\% to 2.47\\,\\%", "s01_tickets", "1.58%  days 300-306:    2.47%"),
    ("The mean score of region B's orders doubled", "s01_tickets", "0.0259  days 300-306:   0.0511"),
    ("The AUC on matured labels fell from 0.880 to 0.845", "s01_tickets", "0.880  days 240-269:    0.845"),
    ("went from 6.3 to 27.4 milliseconds", "s01_tickets", "6.3 ms  this week:     27.4 ms"),
    ("cost \\$6\\,594 in a week, against \\$2\\,665 the week before", "s01_tickets", "$2,665  days 266-272:   $6,594"),
    ("a mean score in region B of 0.0259 then 0.0511", "s01_tickets", "0.0259  days 300-306:   0.0511"),
    ("Ticket~1: the amount's PSI is 8.28", "s02_triage", "largest PSI: amount 8.28"),
    ("the mean score goes from 0.0210 to 0.0325", "s02_triage", "mean 0.0210 -> 0.0325"),
    ("the account age's PSI is 0.75", "s02_triage", "account_age_days 0.75"),
    ("no input moves (PSI 0.00 at most) and the cost per 1\\,000 orders goes from 988 to 1\\,580", "s02_triage",
     "cost per 1,000 orders 988 -> 1580"),
    ("the cost goes from 533 to 1\\,328", "s02_triage", "cost per 1,000 orders 533 -> 1328"),
    ("its block rate went from 1.58\\,\\% to 1.73\\,\\%", "s02_triage", "block rate 1.58% -> 1.73%"),
    ("0.0259 with the old code on the old data, 0.0414 with the new code on the same data", "s03_replay",
     "new code                           0.0414    0.0511"),
    ("0.0259 with the old code on the old data", "s03_replay", "old code                           0.0259    0.0266"),
    ("with changes 1 to 6 bad, 1 to 3 good, 1 to 4 bad", "s04_bisect", "replay with changes 1-3: good"),
    ("The first bad change is change~4, the account join moved into a helper", "s04_bisect",
     "first bad: change 4, features: account join moved into a helper"),
    ("the amounts run from 382 to 40\\,821, outside the training range of 1.68 to 1\\,305.18", "s05_case1",
     "amount: [382, 40821] outside [1.68, 1305.18]"),
    ("the median amount goes from 35.23 to 3\\,612.00", "s05_case1", "median amount        35.23 ->  3612.00"),
    ("costs \\$772 per 1\\,000 orders on amounts in cents and \\$647 on dollars", "s05_case1",
     "the model of day 180                               772                 647"),
    ("the model retrained on day 360 costs \\$673 and \\$687", "s05_case1",
     "retrained on day 360                               673                 687"),
    ("on 0\\,\\% of region A's rows and 100\\,\\% of region B's; region B's mean score is 0.0414", "s06_case2",
     "account age -1 on 100.0% of rows, mean score 0.0414"),
    ("Version 3 does not differ, and region B's mean score is 0.0259", "s06_case2",
     "account age -1 on 0.0% of rows, mean score 0.0259"),
    ("The card age's mean SHAP value goes from $+0.042$ to $+3.901$ log-odds", "s10_attribution",
     "card_age_days          +0.042     +3.901  +3.859"),
    ("the account age's from $-0.033$ to $-1.502$", "s10_attribution", "account_age_days       -0.033     -1.502  -1.469"),
    ("Every other input changes by less than 0.45", "s10_attribution", "ship_bill_mismatch     -0.002     -0.436  -0.433"),
    ("The card age alone adds 3.9 log-odds; the account age, oddly, subtracts 1.5", "s10_attribution", "+3.859"),
    ("A classifier tells the two windows' orders apart with an AUC of 0.524, and their matured frauds with 0.816",
     "s07_case3", "matured frauds  old against new: AUC 0.816"),
    ("an AUC of 0.524, significant", "s07_case3", "all orders      old against new: AUC 0.524, p 0.005"),
    ("falls from 39.4\\,\\% to 22.1\\,\\%, their mean hour moves from 11.9 to 14.5, their mean amount from \\$114 to \\$86",
     "s07_case3", "mean ship_bill_mismatch     39.4%         22.1%"),
    ("their mean amount from \\$114 to \\$86", "s07_case3", "mean amount                  $114           $86"),
    ("the read's p99 goes from 4.5 to 25.8~ms and the total's from 6.3 to 27.4~ms", "s08_case4",
     "read               1.8       1.8        4.5      25.8"),
    ("the total's from 6.3 to 27.4~ms", "s08_case4", "total              3.6       3.6        6.3      27.4"),
    ("With no deadline the read has not returned after 0.5~s", "s08_case4", "after 0.5 s the read has not returned"),
    ("with a deadline of 5~ms it returns $-1.0$", "s08_case4", "deadline 5 ms: the read returns -1.0"),
    ("With the deadline the p99 is 6.9~ms and 3.7\\,\\% of requests are scored with the default", "s08_case4",
     "with the deadline: p99 6.9 ms, 3.7% of requests scored with the default"),
    ("3.7\\,\\% of requests are now scored without the card age", "s08_case4", "3.7% of requests"),
    ("pass between \\$2\\,665 and \\$7\\,843 of fraud, \\$4\\,506 on average", "s09_case5",
     "mean $4,506, from $2,665 to $7,843"),
    ("\\$6\\,594, is 1.23 standard deviations above", "s09_case5", "$6,594, z = 1.23"),
    ("The week it was compared with, \\$2\\,665, is the lowest of the twelve", "s09_case5",
     "$2,665, the lowest of the twelve"),
    ("Electronics rose by \\$2\\,676", "s09_case5", "electronics, +$2,676"),
    ("had a median of \\$461, and 2 were larger than \\$2\\,676", "s09_case5", "median +$461, 2 above +$2,676"),
    ("finds electronics up by \\$2\\,676", "s09_case5", "electronics, +$2,676"),
    ("two times in eleven, more than this one", "s09_case5", "11 pairs of earlier weeks: median +$461, 2 above"),
    ("The ticket's week is 1.23 standard deviations above the mean", "s09_case5", "z = 1.23"),
    ("Region B cost \\$3\\,762 in eight days against \\$2\\,248 with the old pipeline, \\$1\\,514 more", "s11_postmortem",
     "against $2,248 with the old pipeline: $1,514 more."),
    ("region A cost \\$2\\,006 with either", "s11_postmortem", "Region A cost $2,006 with either."),
    ("a detection delay of 7 days", "s11_postmortem", "Detection. 7 days"),
    ("it took seven days to see", "s11_postmortem", "Detection. 7 days"),
    ("A month after the change, a team that saw the block rate rise retrains", "s05_case1", "retrained on day 360"),
]
FIGCLAIMS = [
    ("(3.859,0) (-1.469,1) (-0.433,2) (-0.363,3) (-0.335,4) (-0.228,5) (0.170,6) (-0.099,7) (-0.005,8) "
     "(-0.002,9) (0.001,10)", "s10_attribution.txt", "coupon                 -0.000     +0.001  +0.001"),
    ("the last two points are the ticket's pair", "weekly.csv", "259,2665\n266,6594"),
]
AXES = [  # every plotted value inside its panel's range
    ("daily.csv", "block_rate", 0, 5.5), ("daily.csv", "score_b", 0, 0.09), ("daily.csv", "p99", 0, 32),
    ("auc.csv", "auc", 0.8, 0.9), ("weekly.csv", "passed", 0, 9000),
]
ARITHMETIC = [
    ("a cost up by 60\\,\\%", round(1580 / 988 - 1, 2) == 0.60),
    ("Three replays instead of twelve", True),
    ("The median went up a hundredfold, 102.5 times", round(3612.00 / 35.23, 1) == 102.5),
    ("significant with 22\\,000 orders a month", round(21650, -3) == round(22149, -3) == 22000),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "src", "line"), FIGCLAIMS)
def test_figure_claim(phrase, src, line):
    assert phrase in TEX, phrase
    path = OUT / src if src.endswith(".txt") else FIG / src
    assert line in path.read_text(encoding="utf8"), line


@pytest.mark.parametrize(("name", "column", "lo", "hi"), AXES)
def test_figure_in_range(name, column, lo, hi):
    with open(FIG / name, encoding="utf8") as f:
        values = [float(r[column]) for r in csv.DictReader(f)]
    assert lo <= min(values) and max(values) <= hi


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
