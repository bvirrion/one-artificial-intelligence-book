"""Each number chapter 28's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data; the numbers the prose derives are recomputed."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents" / HERE.name

CLAIMS = [
    ("four of the eighteen status messages in thirty write it otherwise", "s01_discovery",
     "ids written: {'SH-n': 14, 'SH n': 3, 'shipment n': 1}"),
    ("the clerks can take four messages in ten", "s01_discovery", "Four in ten, at most."),
    ("fingerprint cf4e509e786f", "s02_criteria", "the eval suite's fingerprint: cf4e509e786f"),
    ("220 of them status questions", "s02_criteria", "'status': 220"),
    ("0.795, with an interval that stops at 0.843", "s03_system",
     "status right  at least 0.90  n 220  0.795 [0.737, 0.843]   missed"),
    ("0.923 of status questions right is above 0.90, but on 220 of them the interval reaches "
     "down to 0.880", "s03_system", "status right  at least 0.90  n 220  0.923 [0.880, 0.951]"),
    ("no wrong answer in 2\\,041 messages, 0.679 handled, 0.925 of status questions right with "
     "an interval from 0.909, and 0.621 of help questions", "s04_pilot",
     "status right  at least 0.90  n 1166  0.925 [0.909, 0.939]   met"),
    ("2\\,041 messages from 1\\,123 clients", "s04_pilot",
     "shadow pilot: 2041 messages from 1123 clients"),
    ("70 messages leave every criterion open", "s05_rollout",
     "week 2, 5% of the clients not held out: 70 messages from 41 clients"),
    ("70, 459 and 1\\,843 messages", "s05_rollout",
     "week 4, 100% of the clients not held out: 1843 messages from 1025 clients"),
    ("27 clients receive 28 wrong statuses", "s06_regression",
     "28 wrong answers sent to 27 clients in a week"),
    ("invoice 14231 is told that shipment SH-14231 is in transit", "s06_regression",
     "Please call me back about invoice 14231. -> SH-14231: in transit"),
    ("wrong answers 0.055, with an interval from 0.037, missed", "s06_regression",
     "wrong answers at most 0.01  n 400  0.055 [0.037, 0.082]   missed"),
    ("The key accounts show 0.801 of clerk minutes saved", "s07_impact", "0.801 saved"),
    ("0.643 of a held-out client's clerk minutes, from 0.522 to 0.764", "s07_impact",
     "effect -0.643 [-0.764, -0.522] relative to the holdout"),
    ("6\\,439 clerk minutes saved a week, from 5\\,225 to 7\\,653", "s07_impact",
     "clerk minutes saved a week: 6439 [5225, 7653]"),
    ("223 held-out clients", "s07_impact", "5.64 held out (223 clients)"),
    ("1\\,393 of them in four weeks", "s08_report", "a status or a help page: 1393"),
    ("not answer, 649", "s08_report", "or not asked: 649"),
    ("cannot read, 343", "s08_report", "it cannot read: 343"),
    ("0.333 of 7\\,171 messages handed to a clerk", "s08_report",
     "in all 2385 of 7171 messages, 0.333"),
    ("107 clerk hours a week, between 87 and 128", "s08_report",
     "107 clerk hours saved a week [87, 128]"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_figure():
    with open(FIG / "stages.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    bars = {"handled": 0.60, "status": 0.90, "help": 0.50}
    crossing = {c: [r["stage"] for r in rows if float(r[c]) - float(r[c + "minus"]) < bar
                    < float(r[c]) + float(r[c + "plus"])] for c, bar in bars.items()}
    assert all(c[:2] == ["eval", "5"] for c in crossing.values())
    assert sum("25" in c for c in crossing.values()) == 2  # "the 25 % stage on two"


def test_derived():
    assert round(6439 / 60) == 107
    assert 3 + 1 == 4 and 14 + 3 + 1 == 18  # "four of the eighteen"
    assert round(1.96 ** 2 / (381 + 1.96 ** 2), 4) <= 0.01 < 1.96 ** 2 / (380 + 1.96 ** 2)
    assert abs(6.34 - 0.60 - 6) < 0.3  # "almost six minutes wide"
