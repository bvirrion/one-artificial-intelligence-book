"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/02-data-and-features.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/02-data-and-features"

CLAIMS = [
    ("702\\,747 events", "s01_events", "702,747 events: {'login': 426058, 'order': 267327, 'declined': 9362}"),
    ("card 60804 is checking out now", "s01_events", "card 60804: 46 events"),
    ("The count averages 2.29 on frauds and 1.05 on good orders; 5.82\\,\\%", "s02_window",
     "orders with 2 or more in 24 h: 5.82%"),
    ("The count averages 2.29 on frauds and 1.05 on good orders", "s02_window", "1         2.289309  2.0  13.0"),
    ("The count averages 2.29 on frauds and 1.05 on good orders", "s02_window", "0         1.050713  1.0   7.0"),
    ("lifts the offline AUC from 0.870 to 0.955", "s03_daily_join", "without the feature AUC 0.870"),
    ("lifts the offline AUC from 0.870 to 0.955", "s03_daily_join",
     "with the daily table joined on (card, day): offline AUC 0.955"),
    ("the model scores 0.867, below the model without the feature", "s04_served",
     "the same model fed what checkout reads: AUC 0.867"),
    ("never below 1 in training, and can be 0 at checkout. Offline AUC 0.925, served 0.901", "s05_inclusive",
     "smallest value in training 1, at checkout 0"),
    ("Offline AUC 0.925, served 0.901", "s05_inclusive", "offline AUC 0.925, served AUC 0.901"),
    ("agree on 18.88\\,\\% of orders", "s06_asof", "as-of join and point-in-time window agree on 18.88%"),
    ("it is still wrong on 81.12\\,\\% of orders", "s06_asof", "the as-of value is the higher one on 81.12% of orders"),
    ("AUC 0.925 and average precision 0.672. All four views give 0.968 and 0.838", "s07_store",
     "+ 1 view(s): AUC 0.925, AP 0.672"),
    ("AUC 0.925 and average precision 0.672. All four views give 0.968 and 0.838", "s07_store",
     "+ 4 view(s): AUC 0.968, AP 0.838"),
    ("agree on all 8\\,000 reads", "s08_online", "online equals offline on 100.00% of values"),
    ("agree on all 8\\,000 reads", "s08_online", "2000 replayed requests, 4 features each"),
    ("A ten-minute refresh costs 3.2 points of AUC, an hourly one 5.9", "s09_freshness",
     "refresh every    0 s: served AUC 0.968, a recent decline visible on 100%"),
    ("checkout sees a recent decline on 37\\,\\% of the orders that had one", "s09_freshness",
     "refresh every  600 s: served AUC 0.936, a recent decline visible on 37%"),
    ("an hourly one 5.9", "s09_freshness", "refresh every 3600 s: served AUC 0.909, a recent decline visible on 12%"),
    ("the feature lifts AUC to 0.954 offline and served", "s10_backfill",
     "event time     : nonzero on 6.14% of training rows, offline AUC 0.954, served 0.954"),
    ("0.861 offline, 0.846 served", "s10_backfill",
     "processing time: nonzero on 3.92% of training rows, offline AUC 0.861, served 0.846"),
    ("In service its value is 0 on 93.46\\,\\% of requests", "s11_ttl",
     "healthy         : served AUC 0.968, missing on 0.00%, card_orders_24h is 0 on 93.46%"),
    ("Stalled and silent, 0.862, with 99.97\\,\\% of the counts at 0", "s11_ttl",
     "stalled, no TTL : served AUC 0.862, missing on 0.00%, card_orders_24h is 0 on 99.97%"),
    ("99.98\\,\\% of requests see a missing value, and the fallback serves 0.870", "s11_ttl",
     "stalled, TTL 2 h: served AUC 0.870, missing on 99.98%, card_orders_24h is 0 on 100.00%"),
    ("The change in place is refused", "s12_catalogue",
     "refused: card_orders_24h: a changed definition needs a new version (have v1)"),
    ("one at version 2, and the new version is written to its own file", "s12_catalogue", "card_declined_1h_v2.csv"),
]
FIGCLAIMS = [
    ("one minute is almost free, five minutes already costs more than two points", "refresh.csv", "1,0.9672"),
    ("one minute is almost free, five minutes already costs more than two points", "refresh.csv", "5,0.9456"),
    ("Only the point-in-time join scores the same in both", "auc_variants.csv", "3,point in time,0.9248,0.9248"),
    ("serves below the model without the feature", "auc_variants.csv", "1,same-day table,0.9553,0.8671"),
    ("serves below the model without the feature", "auc_variants.csv", "0,none,0.8703,0.8703"),
]
ARITHMETIC = [
    ("The honest count is worth 5.5 points of AUC", round(0.925 - 0.870, 3) == 0.055),
    ("less than the daily table's promised 8.5", round(0.955 - 0.870, 3) == 0.085),
    ("A ten-minute refresh costs 3.2 points of AUC, an hourly one 5.9",
     round(0.968 - 0.936, 3) == 0.032 and round(0.968 - 0.909, 3) == 0.059),
    ("recovers 0.2 points of the 3.2", True),
    ("would drop one worth 8.4 points", round(0.954 - 0.870, 3) == 0.084),
    ("The time to live gains 0.8 points of AUC", round(0.870 - 0.862, 3) == 0.008),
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
