"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/03-training-serving-skew.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/03-training-serving-skew"
B = "batch      : AUC 0.944, blocks 1.45% (evening 1.40%, other 1.48%), $626 per 1,000"
H = "served hour: AUC 0.938, blocks 1.82% (evening 2.48%, other 1.46%), $667 per 1,000"
A = "served, all: AUC 0.929, blocks 5.68% (evening 7.33%, other 4.78%), $1,517 per 1,000"

CLAIMS = [
    ("validated on the test months at an AUC of 0.944", "s05_effect", B),
    ("It blocks 5.68\\,\\% of orders instead of the 1.45\\,\\%", "s06_default", A),
    ("costs \\$1\\,517 per 1\\,000 orders instead of \\$626", "s06_default", B),
    ("agreed on every value", "s03_agree", "hours_since_card_prev    100.00%"),
    ("missing for the 13.25\\,\\% of orders", "s01_batch", "first order on the card (NaN): 13.25%"),
    ("The hour runs from 0 to 23", "s01_batch", "max         23.00                8684.65"),
    ("missing in training, 0.0 at checkout", "s02_online", "hours_since_card_prev      NaN      0.0"),
    ("All twelve features agree on all 1\\,000 orders", "s03_agree", "hour_local               100.00%"),
    ("agrees on none of the 1\\,000 orders", "s04_timezone", "hour_local agrees on 0.00% of 1,000 orders"),
    ("19:00 in the shop is served as hour 0", "s04_timezone", "shop's hour 19 is served as hour  0"),
    ("the block rate rises from 1.45\\,\\% to 1.82\\,\\%, and in the evening from 1.40\\,\\% to 2.48\\,\\%",
     "s05_effect", H),
    ("The cost rises from \\$626 to \\$667", "s05_effect", H),
    ("the AUC falls by only 0.6 points", "s05_effect", H),
    ("scores 0.535 on average instead of 0.072, and 62.80\\,\\% of them are blocked", "s06_default",
     "first orders on a card: mean score 0.535, blocks 62.80%"),
    ("scores 0.535 on average instead of 0.072", "s06_default", "first orders on a card: mean score 0.072, blocks 6.80%"),
    ("76.49\\,\\% of them are blocked", "s06_default", "first orders on a card: mean score 0.678, blocks 76.49%"),
    ("84\\,124 requests logged", "s07_log", "84,124 requests logged to serve_log.jsonl; the first:"),
    ("The hour differs on 100.00\\,\\% of logged requests, the gap on 5.59\\,\\%", "s08_compare",
     "hours_since_card_prev      5.59%"),
    ("The hour differs on 100.00\\,\\% of logged requests", "s08_compare", "hour_local               100.00%"),
    ("changes 2\\,634 decisions", "s09_report", "hours_since_card_prev    5.59%               2634          0.0259"),
    ("changes 401", "s09_report", "           hour_local  100.00%                401          0.0061"),
    ("the 35\\,413 first orders are missing in both paths", "s10_single", "first orders on a card, NaN in both: 35,413"),
    ("No order of the year differs in any feature", "s10_single", "orders where any feature differs: 0 of 267,327"),
    ("The single definition passes under every clock", "s11_parity_test", "TZ=Asia/Tokyo: 0 failures"),
    ("on 1\\,006 hour values and 974 gaps", "s12_mutant",
     "TZ=UTC       : 1980 failures {'hour_local': 1006, 'hours_since_card_prev': 974}"),
    ("On the shop's clock only the gap fails", "s12_mutant", "TZ=Etc/GMT+5 : 974 failures {'hours_since_card_prev': 974}"),
    ("the model costs \\$616 per 1\\,000 orders", "s13_retrain",
     "trained on served, buggy service: AUC 0.944, blocks 1.61%, $616 per 1,000"),
    ("When the service is later fixed it costs \\$635", "s13_retrain",
     "trained on served, fixed service: AUC 0.943, blocks 1.76%, $635 per 1,000"),
]
FIGCLAIMS = [
    ("ordinary evening shoppers are scored as if they were buying at 03:00", "block_hour.csv",
     "21,1.269,2.618,7.544"),
    ("fraud is concentrated at night, from 01:00 to 05:59", "block_hour.csv", "3,13.636,12.987,20.455"),
]
ARITHMETIC = [
    ("costs \\$41 per 1\\,000 orders", 667 - 626 == 41),
    ("by a factor of six and a half", round(2634 / 401, 1) == 6.6),
    ("eighteen times less often", round(100 / 5.59) == 18),
    ("costs \\$19 more per 1\\,000 orders on correct features", 635 - 616 == 19),
    ("nearly quadruples, from 1.45\\,\\% to 5.68\\,\\%", round(5.68 / 1.45, 1) == 3.9),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "csv", "line"), FIGCLAIMS)
def test_figure_claim(phrase, csv, line):
    assert phrase in TEX, phrase
    assert line in (FIG / csv).read_text(encoding="utf8").splitlines(), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
