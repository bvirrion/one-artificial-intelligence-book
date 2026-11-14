"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/13-frontier-safety-frameworks.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/13-frontier-safety-frameworks"

CLAIMS = [
    ("Seven questions, four frameworks, 28 cells, each with a ledger row", "s01_grid",
     "28 cells, 28 with a ledger row"),
    ("so the rule at 0.85 asks for all seven safeguards", "s02_commitment", "score 0.85, 7 in place: continue"),
    ("0.395 at 500, 0.853 at 700 and 0.951 at 1,000", "s03_run", "update   500  0.395"),
    ("0.853 at 700 and 0.951 at 1,000", "s03_run", "update  1000  0.951"),
    ("the first checkpoint at or above 0.80 is update 675", "s03_run", "first checkpoint at or above 0.80: update 675"),
    ("from 0.067 at update 350 to 0.917 at 750", "s03_run", "update   350  0.067"),
    ("0.917 at 750", "s03_run", "update   750  0.917"),
    ("0.670 at 600, 0.693 at 650, then 0.853 at 700", "s03_run", "update   650  0.693"),
    ("0.884 at 800 and 0.822 at 850", "s03_run", "update   850  0.822"),
    ("The evaluations read 0.000, 0.185, 0.740 and 0.880", "s04_cadence", "update   600: 0.740 on 200 sums"),
    ("0.740 and 0.880", "s04_cadence", "update   800: 0.880 on 200 sums"),
    ("the first evaluation to see it is at update 800, 125 updates later", "s04_cadence",
     "first evaluation at or above it: update 800, 125 updates later"),
    ("so the margin is 0.557 and the alert sits at 0.243", "s05_margin",
     "every 200 updates: growth per interval 0.510, margin 0.557, alert at 0.243"),
    ("every 25 updates, 0.159, 0.206 and 0.594", "s05_margin",
     "every  25 updates: growth per interval 0.159, margin 0.206, alert at 0.594"),
    ("its standard error is $\\sqrt{0.8 \\times 0.2 / 200} = 0.0283$", "s05_margin",
     "near the threshold: 0.0283; z = 1.645"),
    ("At update 650 (true 0.693)", "s06_interval", "checkpoint 650, true score 0.693"),
    ("At update 675 (true 0.817) one reading in ten, 0.755, says below", "s06_interval",
     "0.755 [0.702, 0.801]  point: below    interval: not ruled out"),
    ("the highest ending at 0.778", "s06_interval", "0.730 [0.676, 0.778]  point: below    interval: below"),
    ("With no margin, 88.8\\,\\% of schedules see the crossing late, by 107.4 updates on average", "s07_tradeoff",
     "margin 0.00: late  88.8%, unseen 107.4 updates"),
    ("at 0.45, 2.0\\,\\% and 0.5 updates", "s07_tradeoff", "margin 0.45: late   2.0%, unseen   0.5 updates"),
    ("false alarms rise to 14.2\\,\\% at 0.55 and 25.5\\,\\% at 0.60", "s07_tradeoff",
     "margin 0.55: late   0.0%, unseen   0.0 updates on average, false alarms  14.2%"),
    ("25.5\\,\\% at 0.60", "s07_tradeoff", "false alarms  25.5%"),
    ("Any of five beats greedy by up to 0.180 (at update 450)", "s08_elicit",
     "update 450: greedy 0.258  majority 0.247  any of 5 0.438  gap +0.180"),
    ("Greedy reaches 0.80 at about update 687, any of five at about 661", "s08_elicit",
     "greedy reaches 0.80 at about update 687"),
    ("any of five at about 661", "s08_elicit", "any    reaches 0.80 at about update 661"),
    ("Four of five in place", "s09_checklist", "4 of 5 in place; at the threshold the commitment says: pause"),
    ("The alert is raised at update 600 on a reading of 0.740", "s10_report",
     "alert raised at update 600, evaluation 0.740"),
    ("the elicitation gap of 0.180 is outside the buffer", "s10_report", "largest elicitation gap seen: +0.180"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(0.670 - 0.160, 3) == 0.510 and "from 0.160 at update 400 to 0.670 at 600" in TEX
    assert 800 - 675 == 125 and 675 - 600 == 75 and "75 updates before the threshold is crossed" in TEX
    assert 687 - 661 == 26 and "about 26 updates before the greedy one" in TEX
    assert 200 // 25 == 8 and "Evaluating eight times as often only lowers the growth per interval to 0.159" in TEX
    assert round(math.sqrt(0.8 * 0.2 / 200), 4) == 0.0283
    assert all(v < g for v, g in ((0.005, 0.007), (0.060, 0.090), (0.152, 0.177), (0.247, 0.258),
                                  (0.290, 0.350), (0.432, 0.482), (0.613, 0.623), (0.662, 0.672),
                                  (0.823, 0.845), (0.868, 0.895), (0.848, 0.860)))
    assert "the majority vote is below greedy everywhere" in TEX
    assert "nine versions between September 2023 and July 2026" in TEX


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    curve = {int(x["update"]): float(x["score"]) for x in rows("curve.csv")}
    assert len(curve) == 40 and round(curve[675], 3) == 0.817 and round(curve[1000], 3) == 0.951
    evals = [float(x["score"]) for x in rows("evals.csv")]
    assert evals == [0.0, 0.185, 0.74, 0.88, 0.945]
    levels = {x["name"]: float(x["score"]) for x in rows("levels.csv")}
    assert levels["threshold"] == 0.8 and round(levels["alert"], 3) == 0.243
    assert "{0.2430}" in TEX and levels["alert"] == 0.243
    trade = {round(float(x["margin"]), 3): x for x in rows("tradeoff.csv")}
    assert len(trade) == 27 and float(trade[0.0]["late"]) > 0.8 and float(trade[0.65]["late"]) == 0.0
    assert float(trade[0.65]["false"]) > float(trade[0.55]["false"]) > 0
