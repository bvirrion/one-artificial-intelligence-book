"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/11-ml-platforms.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/11-ml-platforms"

CLAIMS = [
    ("keeping all eleven running takes 217 hours a month, a person and a half", "s01_inventory",
     "11 models, 217 hours a month, 19.8 a model"),
    ("a person and a half", "s01_inventory", "in people at 140 hours a month: 1.55"),
    ("Eleven models, 217 hours a month, 19.8 a model: 1.55 people", "s01_inventory", "1.55"),
    ("Search ranking and recommendations cost 34.0 hours each", "s01_inventory",
     "search_rank    search         24.0       6        4.0  34.0  yes"),
    ("new\\_account, promo\\_abuse and returns, are not monitored", "s01_inventory",
     "unmonitored: new_account, promo_abuse, returns"),
    ("the cycle features, train, threshold, features", "s02_dag",
     "refused: cycle: features -> train -> threshold -> features"),
    ("\\texttt{cycle: features -> train -> threshold -> features}", "s02_dag", "cycle: features -> train"),
    ("the weights eff0a1075440, a threshold of 0.2, a test AUC of 0.929 and a cost of \\$728", "s03_run",
     "{'weights': 'eff0a1075440', 'threshold': 0.2, 'auc': 0.929, 'cost': 728}"),
    ("the same again runs none", "s04_cache", "the same again            ran: nothing"),
    ("Pricing a blocked good order at \\$40 reruns the threshold, the evaluation and the registration: the "
     "threshold stays at 0.2 and the cost is \\$823", "s04_cache",
     "{'weights': 'eff0a1075440', 'threshold': 0.2, 'auc': 0.929, 'cost': 823}"),
    ("With 200 trees the training reruns too: AUC 0.927, threshold 0.12, cost \\$787", "s04_cache",
     "{'weights': 'd13e1557ee6f', 'threshold': 0.12, 'auc': 0.927, 'cost': 787}"),
    ("the cached rerun runs nothing and registers the old model with its old report, a cost of \\$728",
     "s05_stale_cache", "card_orders_24h v2, ran nothing"),
    ("served version 2's inputs it blocks 1.53\\,\\% and costs \\$798", "s05_stale_cache",
     "served on v2: blocks 1.53%, cost per 1,000 798"),
    ("A run without a cache retrains on version 2: AUC 0.939, \\$715, and \\$715 served", "s05_stale_cache",
     "served on v2: blocks 1.72%, cost per 1,000 715"),
    ("AUC 0.939, \\$715", "s05_stale_cache", "{'weights': 'c17c93d4a28b', 'threshold': 0.22, 'auc': 0.939, 'cost': 715}"),
    ("In production, the service computes version 2 and the model costs \\$798. A model trained on version 2 "
     "would cost \\$715", "s05_stale_cache", "cost per 1,000 798"),
    ("the second and third run five", "s06_config", "new_account  ran: labels, train, threshold, evaluate, register"),
    ("The fraud on new accounts gets an AUC of 0.994, the takeovers 0.899", "s06_config",
     "{'weights': 'b9112620c825', 'threshold': 0.04, 'auc': 0.994, 'cost': 92}"),
    ("the takeovers 0.899", "s06_config", "{'weights': '207156b62397', 'threshold': 0.18, 'auc': 0.899, 'cost': 718}"),
    ("the same weights, c17c93d4a28b, and cost, \\$715, as the run without a cache", "s06_config",
     "card_orders_24h v2, order_risk ran: features, train, threshold, evaluate, register"),
    ("c17c93d4a28b", "s05_stale_cache", "c17c93d4a28b"),
    ("A configuration without an owner is refused", "s06_config", "refused: order_risk: no owner"),
    ("Fourteen declarations under eleven names", "s07_shared_features", "14 declarations, 11 names"),
    ("has two definitions, windows of 168 and 720 hours", "s07_shared_features",
     "one name, 2 definitions: user_spend_7d: windows 168 h and 720 h"),
    ("The two card counts differ on 2.5\\,\\% of all orders and 4.8\\,\\% of frauds", "s07_shared_features",
     "frauds      mean 1.289 against 1.185, differ on 4.8%"),
    ("the 24-hour count averages 0.051 on good orders against 0.025", "s07_shared_features",
     "good orders mean 0.051 against 0.025, differ on 2.5%"),
    ("the two numbers differ on 2.5\\,\\% of orders", "s07_shared_features", "differ on 2.5%"),
    ("From 12 to 28 monitors a model, 183 for the fleet", "s08_monitoring_by_default",
     "fleet: 183 monitors, each checked once a day"),
    ("From 12 to 28 monitors", "s08_monitoring_by_default", "search_rank     28 monitors"),
    ("With a band of 2 standard deviations they would send 58.3 false pages a week, with 3, 3.5", "s08_monitoring_by_default",
     "band of 2.0 sd:  58.3 false pages a week"),
    ("with 3, 3.5", "s08_monitoring_by_default", "band of 3.0 sd:   3.5 false pages a week"),
    ("One false page a week for the fleet needs a band of 3.36", "s08_monitoring_by_default",
     "one false page a week for the fleet: a band of 3.36 sd"),
    ("19.8 hours a month a model without the platform, 4 with", "s09_cost_model",
     "toil a model: 19.8 hours a month without, 4 with"),
    ("For 11 models, 217 hours a month without against 377 with", "s09_cost_model", "    11      217            377"),
    ("for 20, 395 against 418", "s09_cost_model", "    20      395            418"),
    ("for 25, 494 against 441", "s09_cost_model", "    25      494            441"),
    ("for 40, 790 against 509", "s09_cost_model", "    40      790            509"),
    ("2.27 incidents a year a model", "s10_break_even", "fleet: 19.8 hours a month and 2.27 incidents a year a model"),
    ("The break-even fleet is 21.5 models; 60.0 if a model's toil were 10 hours a month, 12.8 if it were 30",
     "s10_break_even", "toil 10 hours a month:  60.0 models"),
    ("12.8 if it were 30", "s10_break_even", "toil 30 hours a month:  12.8 models"),
    ("brings it to 18.6 and 16.4 models", "s10_break_even", "25% of incidents removed:  18.6 models"),
    ("18.6 and 16.4 models", "s10_break_even", "50% of incidents removed:  16.4 models"),
    ("it rises to 24.2, 32.5 and 49.5", "s10_break_even", "10% of models off the paved path:  24.2 models"),
    ("24.2, 32.5 and 49.5", "s10_break_even", "50% of models off the paved path:  49.5 models"),
    ("with 30\\,\\% of the fleet off the path the break-even rises from 21.5 to 32.5 models, and with half of "
     "it, to 49.5", "s10_break_even", "30% of models off the paved path:  32.5 models"),
    ("half of the incidents removed lowers the break-even from 21.5 to 16.4 models", "s10_break_even",
     "break-even: 21.5 models"),
    ("a fleet of heavy ones 13", "s10_break_even", "12.8 models"),
    ("needs 60 of them", "s10_break_even", "60.0 models"),
]
FIGCLAIMS = [
    ("The dots are the break-even fleet sizes, 21.5, 16.4 and 32.5 models", "breaks.csv", "with,21.5,"),
    ("21.5, 16.4 and 32.5", "breaks.csv", "incidents,16.4,"),
    ("21.5, 16.4 and 32.5", "breaks.csv", "off_path,32.5,"),
    ("with no platform (19.8 hours a model)", "cost.csv", "1,19.8,"),
]
ARITHMETIC = [
    ("the platform would cost 160 hours a month more", 377 - 217 == 160),
    ("At 25 models it saves 53 hours a month, at 40, 281", 494 - 441 == 53 and 790 - 509 == 281),
    ("two engineers, 280 hours a month, plus the build spread over three years, about 47 more",
     2 * 140 == 280 and round(2 * 140 * 6 / 36) == 47),
    ("Each model then saves about 15 hours a month", round(19.758 - 4 - 20 / 36) == 15),
    ("the features over 700\\,000 events", True),
    ("they disagree on one order in forty", round(1 / 0.025) == 40),
    ("a configuration of three lines", True),
    ("A changed price for a blocked good order reruns three steps of eight", True),
    ("A change of trees reruns four", True),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "src", "line"), FIGCLAIMS)
def test_figure_claim(phrase, src, line):
    assert phrase in TEX, phrase
    assert line in (FIG / src).read_text(encoding="utf8"), line


def test_figure_in_range():
    with open(FIG / "cost.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert all(0 <= float(r[c]) <= 820 for r in rows for c in ("without", "with", "incidents", "off_path"))
    assert rows[-1]["n"] == "40"


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
