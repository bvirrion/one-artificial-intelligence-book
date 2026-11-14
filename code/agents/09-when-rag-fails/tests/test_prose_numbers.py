"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives from the outputs are recomputed; the figure data is
checked against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/09-when-rag-fails.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/09-when-rag-fails"

CLAIMS = [
    ("370\\,464 parameters, a loss falling from 2.03 to 0.32", "s01_world",
     "READER: 370,464 parameters, 8000 steps"),
    ("370\\,464 parameters, a loss falling from 2.03 to 0.32", "s01_world",
     "loss: 2.03 0.72 0.43 0.37 0.32"),
    ("READER answers Mortor, citing the second passage", "s01_world",
     "-> Reply(text='Mortor', cited=2"),
    ("READER answers 0.880 of the fresh towns' questions right, and 0.830 of the world towns'",
     "s02_accuracy", "fresh towns: answer right 0.880, right passage cited 0.907"),
    ("READER answers 0.880 of the fresh towns' questions right, and 0.830 of the world towns'",
     "s02_accuracy", "world towns: answer right 0.830, right passage cited 0.885"),
    ("0.907 and 0.885", "s02_accuracy", "right passage cited 0.885"),
    ("READER follows the changed passage 331 times in 400 and its training once", "s03_conflict",
     "400 world facts, passage changed: {'passage': 331, 'memory': 1, 'other': 68}"),
    ("a memorization ratio of 0.003", "s03_conflict", "memorization ratio: 0.003"),
    ("it gives the true value 0.018 of the time, against 0.025 for fresh towns", "s08_unanswerable",
     "fresh towns: answered 0.995; the true value 0.025"),
    ("it gives the true value 0.018 of the time, against 0.025 for fresh towns", "s08_unanswerable",
     "world towns: answered 0.995; the true value 0.018"),
    ("With one other passage, 0.830 or 0.860; with seven, 0.710 when it comes first, 0.250 in the "
     "middle and 0.310 last", "s04_distractors", "          1   0.830   0.830   0.860"),
    ("With one other passage, 0.830 or 0.860; with seven, 0.710 when it comes first, 0.250 in the "
     "middle and 0.310 last", "s04_distractors", "          7   0.710   0.250   0.310"),
    ("For the 63 towns with a new mayor, READER names last month's every time", "s05_stale",
     " 63 towns, new mayor : right today 0.000, last month's 1.000"),
    ("For the 237 others it is right every time", "s05_stale",
     "237 towns, same mayor: right today 1.000"),
    ("Keeping only the newest hit about each fact, it is right in all 63", "s06_dates",
     " 63 towns, new mayor , newest  : right today 1.000"),
    ("READER still names last month's mayor in all 63 towns", "s06_dates",
     " 63 towns, new mayor , all hits: right today 0.000, last month's 1.000"),
    ("Eight of the 194 right answers cite a passage that does not hold them", "s07_cite_check",
     "answer right 0.485; right answer, another passage cited: 8"),
    ("The citation precision is 0.465", "s07_cite_check",
     "citation precision (the cited passage states the answer): 0.465"),
    ("here it flags all 206 wrong answers and the 8 right ones", "s07_cite_check",
     "the check flags 214: 8 right answers cited wrongly, 206 of the 206 wrong answers"),
    ("answers 1526 for Limfendun, which is right and is in passage 1, and cites passage 4, about "
     "Umsorkel, founded in 1275", "s07_cite_check", "When was Limfendun founded? -> [4] 1526"),
    ("answers 1526 for Limfendun, which is right and is in passage 1, and cites passage 4, about "
     "Umsorkel, founded in 1275", "s07_cite_check", "[4] Umsorkel was founded in 1275."),
    ("READER answers 0.995 of the questions no passage answers", "s08_unanswerable",
     "a value from another passage 0.545"),
    ("\\texttt{1tor} for a year", "s08_unanswerable", "When was Nimvintal founded? -> [2] 1tor"),
    ("a threshold of 2 answers 0.688 of the questions and gets 0.429 of those right, against "
     "0.306; it still answers 0.630", "s09_abstain",
     "      2.0     0.688                0.429                  0.630"),
    ("accuracy rises from 0.306 to about 0.44 by a threshold of 3", "s09_abstain",
     "      3.0     0.650                0.438                  0.580"),
    ("0.552 even at a threshold of 4", "s09_abstain",
     "      4.0     0.613                0.437                  0.552"),
    ("the passage ignored among seven others 0.627", "s10_taxonomy",
     "ignored among 7 others         300 cases  rate 0.627 [0.571, 0.679]"),
    ("a conflict not followed 0.157", "s10_taxonomy", "rate 0.157 [0.120, 0.202]"),
    ("a stale answer 0.993", "s10_taxonomy", "rate 0.993 [0.976, 0.998]"),
    ("a right answer cited wrongly 0.037", "s10_taxonomy", "135 cases  rate 0.037"),
    ("an unanswerable question answered 0.997", "s10_taxonomy", "rate 0.997 [0.981, 0.999]"),
    ("1\\,822 seconds this time", "s01_world", "8000 steps, 1822 s"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(0.485 * 400) == 194 and round(331 / 400, 3) == 0.828
    assert round(1 / 332, 3) == 0.003  # the memorization ratio, memory over memory plus passage
    assert 400 - 214 == 186 and round(186 / 400, 3) == 0.465
    assert round(1822 / 60) == 30 and "about half an hour" in TEX


def test_figure_data():
    rows = {int(r["others"]): r for r in csv.DictReader((FIG / "distractors.csv").open())}
    out = (OUT / "s04_distractors.txt").read_text(encoding="utf8")
    for k in (0, 1, 3, 5, 7):
        r = rows[k]
        assert f"{k:11}   {r['first']}   {r['middle']}   {r['last']}" in out
    assert all(float(rows[k]["first"]) >= float(rows[k][p]) for k in range(3, 8)
               for p in ("middle", "last"))
    assert float(rows[2]["first"]) > float(rows[1]["first"])  # the noise the prose names
    ab = {r["threshold"]: r for r in csv.DictReader((FIG / "abstain.csv").open())}
    assert ab["2.00"]["answered"] == "0.688" and ab["2.00"]["right"] == "0.429"
    assert max(float(r["right"]) for r in ab.values()) < 0.445
    assert min(float(r["answered"]) for r in ab.values()) > 0.45  # inside the axis
    fail = {r["name"]: r for r in csv.DictReader((FIG / "failures.csv").open())}
    assert fail["ignored among 7 others"]["rate"] == "0.627"
    assert fail["right cited wrongly"]["n"] == "135" and fail["stale not today's answer"]["low"] == "0.976"
