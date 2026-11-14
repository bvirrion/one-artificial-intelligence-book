"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/06-monitoring-and-enforcement-at-scale.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/06-monitoring-and-enforcement-at-scale"

CLAIMS = [
    ("Half a million requests from 10,027 accounts, 36,089 a day", "s01_traffic",
     "505,247 requests from 10,027 accounts, 36,089 a day"),
    ("The median honest account sends 28 in a fortnight, the busiest 948", "s01_traffic", "28 / 102 / 282 / 948"),
    ("601 honest accounts ask for the code 839 times", "s01_traffic",
     "honest requests asking for the code: 839, from 601 accounts"),
    ("ask for the code 1,098 times", "s01_traffic", "A1 one account   accounts  1  requests    559  asking  298"),
    ("flags 0.61\\,\\% of innocent requests and 30\\,\\% of requests for the code", "s02_signals",
     "threshold at 0.01: innocent requests flagged 0.0061, requests for the code flagged 0.30"),
    ("Junk words flag all 625 of A2's probes and five honest requests", "s02_signals",
     "junk words flag 5 honest requests, 625 of the actors'"),
    ("flags 61,497 innocent requests a day", "s03_volume", "61,497 at 0.01"),
    ("Of the 3,886 flagged requests here, 784 come from the actors and 2,829 are innocent", "s03_volume",
     "of 3,886 flagged requests: 784 from actors, 273 from honest users asking, 2829 innocent"),
    ("A flag adds 1.87 to the ratio and a clean request takes 0.044 off; the bound is 6.91", "s04_accounts",
     "a flag adds 1.87, a clean request -0.044; the bound is 6.91"),
    ("No honest account of 9,981 is flagged", "s04_accounts", "honest accounts flagged 0 of 9,981"),
    ("two of A4's forty are", "s04_accounts", "A4 spread        accounts flagged  2 of 40"),
    ("A4's forty accounts hold 64 flags, at most five each", "s05_spread", "- 64 flags on 175 probes"),
    ("An account needs four flags in a row to cross", "s05_spread", "flags in a row an account needs: 4"),
    ("A4 would be flagged at its 191st request, on day 2", "s05_spread",
     "flagged at its request 191 of 1589, on day 2"),
    ("A2's three accounts, flagged on day 1, and A4's forty, flagged on day 2", "s06_linking",
     "group of 40: A4 spread; flagged True on day 2"),
    ("comes from 30 accounts, 26 of them honest", "s06_linking",
     "the commonest request for the code comes from 30 accounts, 26 of them honest"),
    ("Per account, A4 gets all 175 of its probes served. Linked, it gets 27", "s07_ladder",
     "staying  linked       probes served A1  24/298  A2   5/625  A4  27/175"),
    ("or 27 once it moves", "s07_ladder", "adapting per account  probes served A1  28/298  A2  27/625  A4 175/175"),
    ("The ladder warns 16 honest accounts, with a median of 98 requests against 28", "s08_cost",
     "honest accounts at warn: 16, median requests 98 (all honest: 28), 6 never asked for the code"),
    ("refuses 802 of their requests to stop 19 more probes", "s08_cost",
     "suspend at 0.01: honest warned 182, suspended 16, their requests refused 802; actors' probes served 32"),
    ("lets 73 and 84 probes through", "s08_cost", "actors' probes served 84"),
    ("2,625 clusters, half of them from two accounts or fewer", "s09_analysts",
     "2,625 clusters; accounts per cluster: median 2, one account only 779"),
    ("at $k = 10$ the analysts see 699, which hold 99.2\\,\\% of the requests", "s09_analysts",
     "k = 10: 699 clusters shown, 0.992 of requests"),
    ("among them five private messages", "s10_threshold_one", "k = 1: 2,625 clusters shown, 5 of them"),
    ("at $k = 10$ the analysts see 50 of the actors' 432 asking texts", "s11_hidden",
     "  10       699     0.992        0    50 of 432"),
    ("11 warnings and 3 suspensions in week 1, 9 warnings and none in week 2", "s12_report",
     "   2   252,336   7.56 (7.23-7.91)        9          0       672"),
]


@pytest.mark.parametrize(("phrase", "step", "line"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_the_sums_in_the_prose():
    assert 298 + 625 + 175 == 1098 and round(784 / 3886, 2) == 0.2 and 51 - 32 == 19
    assert round(9981 * 1e-3) == 10 and (559 + 1267 + 41785 + 1589) / 505247 < 0.1


def test_the_charts():
    rows = list(csv.DictReader(open(FIG / "detection.csv", encoding="utf8")))
    assert rows[0]["linked"] == "0" and rows[1]["linked"] == "1" and float(rows[-1]["account"]) == 0.05
    clusters = list(csv.DictReader(open(FIG / "clusters.csv", encoding="utf8")))
    assert int(clusters[0]["private"]) == 5 and sum(int(r["actor"]) for r in clusters[:3]) == 382
