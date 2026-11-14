"""Each number chapter 26's prose quotes from a run: the phrase is in the text, and the number is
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
    ("they are half of its traffic, 525 of 1\\,000 documents", "s01_customer",
     "a week of 1000 documents: email 203, label 191, letter 131"),
    ("Twenty of twenty, every field right", "s02_demo",
     "straight through: 20 of 20; weight right: 20 of 20"),
    ("On a week of real traffic, 0.650 of the documents go straight through", "s03_traffic",
     "a week: straight through 0.650"),
    ("e-mails 0.926, labels 0.995, letters 0.870", "s03_traffic",
     "email      203 documents, straight through 0.926"),
    ("e-mails 0.926, labels 0.995, letters 0.870", "s03_traffic",
     "letter     131 documents, straight through 0.870"),
    ("and US labels 0.042", "s03_traffic", "us_label    24 documents, straight through 0.042"),
    ("The first answer covers 0.52 of the volume", "s04_questions", "kinds 3, volume 0.52"),
    ("finds five more kinds and brings it to 0.88", "s04_questions",
     "new: chat, invoice, manifest, pounds, table; kinds 8, volume 0.88"),
    ("gets nothing, as it usually does", "s04_questions",
     "Not that I know of.  new: -; kinds 11, volume 1.00"),
    ("all three are met", "s05_criteria", "3 met, 0 with no data, of 3"),
    ("intervals from 0.566 to 1.000 for five labels", "s05_criteria",
     "label     straight >= 0.80  n   5  1.000 [0.566, 1.000]   open"),
    ("and eight have no data at all", "s05_criteria", "0 met, 8 with no data, of 13"),
    ("0.670 straight through, the 0.90 criterion missed with an interval of 0.602 to 0.731",
     "s06_pilot", "all       straight >= 0.90  n 200  0.670 [0.602, 0.731]   missed"),
    ("22 of 25 letters and 12 of 12 faxes", "s06_pilot",
     "letter    straight >= 0.80  n  25  0.880 [0.700, 0.958]   open"),
    ("22 of 25 letters and 12 of 12 faxes", "s06_pilot",
     "fax       straight >= 0.80  n  12  1.000 [0.758, 1.000]   open"),
    ("miss it on seven to fifteen documents each", "s06_pilot",
     "invoice   straight >= 0.80  n  15  0.000 [0.000, 0.204]   missed"),
    ("miss it on seven to fifteen documents each", "s06_pilot",
     "manifest  straight >= 0.80  n   7  0.000 [0.000, 0.354]   missed"),
    ("The demo gap is 0.350", "s07_gap", "demo 1.000, traffic 0.650: demo gap 0.350"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def gap_parts():
    rows = (OUT / "s07_gap.txt").read_text(encoding="utf8").split("\n")[3:]
    return {r.split()[0]: float(r.split()[-1]) for r in rows if r.strip()}


def test_parts_of_the_gap():
    part = gap_parts()
    assert "0.033 of it" in TEX and "The other 0.317" in TEX and "0.291 by themselves" in TEX
    assert round(part["email"] + part["label"] + part["letter"], 3) == 0.033
    five = ("invoice", "chat", "manifest", "pounds", "reply")
    assert round(sum(part[k] for k in five), 3) == 0.291
    assert round(0.350 - 0.033, 3) == 0.317


def test_figure():
    with open(FIG / "gap.csv", encoding="utf8") as f:
        rows = {r["kind"]: r for r in csv.DictReader(f)}
    assert len(rows) == 11 and rows["letter"]["traffic"] == "0.870"
    assert [k for k, r in rows.items() if r["demo"] != "nan"] == ["email", "label", "letter"]
    assert sum(float(r["traffic"]) < 0.05 for r in rows.values()) == 6  # "the six bars"


def test_derived():
    assert 203 + 191 + 131 == 525  # "half of its traffic"
    assert 0.22 + 0.18 + 0.12 == pytest.approx(0.52)  # the first answer's volume
    assert round(22 / 25, 3) == 0.880
    assert "the last two at 4 and 2\\,\\% of the volume" in TEX
    assert "at 4\\,\\% of documents, and the US labels, at 2\\,\\%" in TEX
