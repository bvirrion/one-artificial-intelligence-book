"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives from the outputs are recomputed; the figure data is
checked against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/06-project-an-extraction-service.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/06-project-an-extraction-service"

CLAIMS = [
    ("8\\,000 training documents and 500 dev from four families", "s01_generate",
     "train  8000 documents"),
    ("500 test from six, 163 of them invoices and chats", "s01_generate", "invoice 85"),
    ("500 test from six, 163 of them invoices and chats", "s01_generate", "chat 78"),
    ("the longest test document has 280 characters", "s01_generate",
     "longest test document: 280 characters (email)"),
    ("The invoice writes 11/30/2026 for a shipment of 30 November", "s01_generate",
     "shipped 11/30/2026"),
    ("An e-mail writes the same day as 30/11/2026", "s01_generate", "sent 30/11/2026"),
    ("score 0.955 on dev and 0.957 on the seen families of test, and 0.568 on the new ones",
     "s02_baseline", "mean                 0.955         0.957         0.568"),
    ("The one field they miss on dev is pieces, at 0.748", "s02_baseline",
     "pieces               0.748"),
    ("the loss falls from 2.134 to 0.003", "s03_model", "loss 2.134 to 0.003"),
    ("The run takes about 19 minutes on one core", "s03_model", "5000 steps, 1133 s"),
    ("the 280-character e-mail raises an \\texttt{IndexError}", "s03_model",
     "IndexError: index out of range in self"),
    ("The training set left out the 68 training documents", "s03_model",
     "EXTRACTOR: 7932 training documents"),
    ("on dev, 491 records pass, one is repaired, five stay invalid and three documents are too long",
     "s04_validate", "dev {'ok': 491, 'invalid': 5, 'repaired': 1, 'too long': 3}"),
    ("the service scores 0.980 on dev and 0.983 on the seen families of test, and 0.026 on the new",
     "s04_validate", "mean                 0.980         0.983         0.026"),
    ("where 125 of 163 documents stay invalid", "s04_validate", "'invalid': 125"),
    ("The 22 records the repair made valid", "s04_validate", "'repaired': 22"),
    ("the new families' interval, from 0.016 to 0.037", "s05_eval",
     "all               0.983 [0.970, 0.996]      0.026 [0.016, 0.037]"),
    ("C1 gains 31 points and is accepted", "s06_gate", "C1 - current: 0.311 [0.259, 0.363]"),
    ("C2 loses two and is rejected", "s06_gate", "C2 - C1: -0.020 [-0.025, -0.014]"),
    ("C3 costs 0.3 points with a lower end of $-0.009$", "s06_gate",
     "C3 - C1: -0.003 [-0.009, 0.003]"),
    ("the shipped service gets 0.3\\,\\% of the fields of a misread scan wrong", "s07_errors",
     "misread                             37         0.003"),
    ("and 8.9\\,\\% of a new family's", "s07_errors",
     "new family                         163         0.089"),
    ("score 1.000 on the dates of e-mails and invoices, against 0.537 strictly", "s07_errors",
     "regex                                        0.537     1.000"),
    ("scores 0.960 against the shipped service's 0.949", "s07_errors",
     "shipped with C2                              0.497     0.960"),
    ("scores 0.960 against the shipped service's 0.949", "s07_errors",
     "shipped                                      0.949     0.949"),
    ("is 3 April in an e-mail and 4 March in an invoice, and C2 reads both as 4 March",
     "s07_errors", "email   03/04/2026  label 2026-04-03  shipped 2026-04-03  C2 2026-03-04"),
    ("is 3 April in an e-mail and 4 March in an invoice, and C2 reads both as 4 March",
     "s07_errors", "invoice 03/04/2026  label 2026-03-04  shipped 2026-03-04  C2 2026-03-04"),
    ("the targets are met on dev, 0.983, and on the seen families of test, 0.977", "s08_report",
     "test seen  0.977 [0.962, 0.992]  n 337  target 0.95: met"),
    ("the estimate is 0.911 and the interval reaches 0.871", "s08_report",
     "test new   0.911 [0.871, 0.951]  n 163  target 0.90: not shown"),
    ("19 of 500 test documents are refused", "s08_report",
     "test: {'returned': 481, 'too long': 3, 'invalid': 16}"),
    ("25 of the 481 records returned hold a wrong field", "s08_report",
     "returned with a wrong field: 25 of 481"),
    ("chats with a wrong city, letters with a wrong day, invoices with a wrong count of pieces",
     "s08_report", "  chat    destination   4\n  letter  date          3\n  invoice pieces        3"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 8000 - 7932 == 68 and round(1133 / 60) == 19
    assert 491 + 5 + 1 + 3 == 500 and 3 + 5 == 8 and "eight of the 500 dev documents are refused" in TEX
    assert 0.568 / 0.026 > 20 and "more than twenty times below" in TEX
    assert 3 + 16 == 19 and round(25 / 481, 3) == 0.052 and "5.2\\,\\%" in TEX
    assert round(7 / 8 / 300, 3) == 0.003 and "one record of 300" in TEX
    assert round(0.963 - 0.960, 3) == 0.003 and "better by a third of a point" in TEX
    assert 337 * 8 == 2696 and "2\\,696 fields" in TEX
    half_fields = 1.96 * (0.983 * 0.017 / 2696) ** 0.5
    assert 2.5 < (0.996 - 0.970) / 2 / half_fields < 3 and "nearly three times narrower" in TEX
    assert 259 + 37 > 0 and "259 documents have none, 37 a misread scan, 69 a slash date" in TEX


def test_figure_data():
    fields = {r["field"]: r for r in csv.DictReader((FIG / "fields.csv").open())}
    assert fields["pieces"]["regex_dev"] == "0.748" and fields["pieces"]["model_dev"] == "0.982"
    assert fields["shipment"]["model_new"] == "0.000" and fields["service"]["model_new"] == "0.092"
    lose = [f for f, r in fields.items() if float(r["model_new"]) < float(r["regex_new"])]
    assert len(lose) == 6 and "it loses on six fields" in TEX
    assert all(float(fields[f]["model_new"]) < 0.03 for f in ("origin", "destination"))
    assert all(float(r["model_dev"]) > float(r["regex_dev"])
               for f, r in fields.items() if f in ("origin", "destination", "pieces", "carrier"))
    gain = {f: float(r["model_dev"]) - float(r["regex_dev"]) for f, r in fields.items()}
    assert round(gain["pieces"], 2) == 0.23 and "23 on the pieces" in TEX
    assert sorted(f for f, g in gain.items() if g < 0) == ["date", "shipment", "weight"]
    assert 0.01 <= -max(g for g in gain.values() if g < 0) and min(gain.values()) >= -0.05
    noise = {r["kind"]: r for r in csv.DictReader((FIG / "noise.csv").open())}
    assert [noise[k]["documents"] for k in noise] == ["259", "37", "69", "163", "3"]
    assert noise["misread"]["shipped"] == "0.003" and noise["new family"]["shipped"] == "0.089"
    assert noise["new family"]["first"] == "0.974" and noise["too long"]["first"] == "1.000"
