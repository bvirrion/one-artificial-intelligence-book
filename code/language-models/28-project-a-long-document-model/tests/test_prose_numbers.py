"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. s12 measures memory, named in MEASURED.txt with
s09, and its numbers are checked as phrases only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/28-project-a-long-document-model.tex").read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/28-project-a-long-document-model"

CLAIMS = [
    ("The needle is 9 tokens and the question 7", "s01_task", "the needle, 9 tokens"),
    ("The needle is 9 tokens and the question 7", "s01_task", "the question, 7 tokens"),
    ("the code lies 379 to 503 back, and every check passes", "s01_task",
     "the code 379 to 503 tokens before the question, checks: pass"),
    ("75 of 300 answers sit in the last 128 tokens", "s01_task",
     "answer in the last 128 tokens in 75 of 300 documents"),
    ("one document holds the answer twice", "s01_task", "answer twice in 1 of 300 documents"),
    ("Trained in 45 laptop seconds, recall 1.000 on its own windows", "s02_trunc_baseline",
     "45 laptop seconds:\n  recall 1.000 on needles in its window"),
    ("0.220, 0.257 and 0.253 on the cut documents", "s02_trunc_baseline",
     "L =  256: recall 0.220"),
    ("0.220, 0.257 and 0.253 on the cut documents", "s02_trunc_baseline",
     "L =  512: recall 0.257"),
    ("0.220, 0.257 and 0.253 on the cut documents", "s02_trunc_baseline",
     "L = 1024: recall 0.253"),
    ("against 3.211", "s02_trunc_baseline", "the answer left out: 3.211"),
    ("the needle is lost in all 300", "s02_trunc_baseline", "needle lost in 300 of 300 documents"),
    ("Every code up to 126 back is read, even with its needle cut", "s03_gpt_short",
     " 120 to 126                    8   1.000  the code, not all"),
    ("from 127 back, recall is 0.243 and 0.226", "s03_gpt_short", " 127 to 255                  152   0.243"),
    ("from 127 back, recall is 0.243 and 0.226", "s03_gpt_short", " 256 to 511                  301   0.226"),
    ("up to 119 back the whole needle is in the window", "s03_gpt_short",
     "   0 to 119                  139   1.000  the whole needle"),
    ("with rotary positions and 167\\,168 parameters", "s04_gpt_long", "167,168 parameters"),
    ("in place of attention, 162\\,176 parameters", "s07_ssm", "162,176 parameters"),
    ("while the training loss falls from 3.593 to 2.988", "s04_gpt_long",
     "  50                        1.000        3.593"),
    ("while the training loss falls from 3.593 to 2.988", "s04_gpt_long",
     " 400                        1.000        2.988"),
    ("1.000 at 256 and 512 and 0.833 at 1\\,024. 336 laptop seconds, 0.84 a step", "s04_gpt_long",
     "256 1.000, 512 1.000, 1024 0.833\nlaptop seconds: 336, 0.84 a step"),
    ("Recall 0.257 at every length, between 0.21 and 0.29 during training", "s05_window",
     "0.26 0.29 0.29 0.25 0.21 0.25 0.25 0.29\nrecall on 300 documents of each length: "
     "256 0.257, 512 0.257, 1024 0.257"),
    ("the nearest code is 379 back and two blocks reach 126", "s05_window",
     "the nearest code is 379 tokens back; two blocks reach 126 at most"),
    ("\\texttt{\\&}, which is the code of 77 of them", "s05_window", "its answers: '&' 300"),
    ("\\texttt{\\&}, which is the code of 77 of them", "s05_window", "the codes:   '&' 77"),
    ("Recall 0.230 at 256, 0.363 at 512 and 0.230 at 1\\,024", "s06_sparse",
     "256 0.230, 512 0.363, 1024 0.230"),
    ("the 50 codes that land on a summary cell are all read, and of the others 0.236", "s06_sparse",
     "codes on a summary cell: 50 of 300, recall 1.000; elsewhere 0.236"),
    ("reading the cells and nothing else would give 0.375", "s06_sparse", "x 0.25 = 0.375"),
    ("$1/6 + 5/6 \\times 0.25 = 0.375$", "s06_sparse", "0.167 + 0.833 x 0.25 = 0.375"),
    ("Recall 0.257 at every length and the same answer for all 300 documents", "s07_ssm",
     "its answers on 300 documents of 512: '&' 300"),
    ("The slowest decay is 0.9904 and 0.9913 after training, against 0.9900 at the start",
     "s07_ssm", "trained, block 0: slowest decay 0.9904"),
    ("The slowest decay is 0.9904 and 0.9913 after training, against 0.9900 at the start",
     "s07_ssm", "trained, block 1: slowest decay 0.9913"),
    ("The slowest decay is 0.9904 and 0.9913 after training, against 0.9900 at the start",
     "s07_ssm", "at the start, block 0: slowest decay 0.9900"),
    ("fall from 64 to 2 and 8 of 512", "s07_ssm", "2 of 512 at least 0.99"),
    ("fall from 64 to 2 and 8 of 512", "s07_ssm", "8 of 512 at least 0.99"),
    ("fall from 64 to 2 and 8 of 512", "s07_ssm", "64 of 512 at least 0.99"),
    ("its loss falls from 5.317 to 4.639", "s07_ssm",
     "training loss: 5.317 5.021 4.953 5.113 4.814 4.727 4.615 4.639"),
    ("The chosen chunk holds the needle 0.727, 0.587 and 0.457 of the time", "s08_retrieve",
     "  256       6                0.727   0.800       1.000     0.268"),
    ("recall is 0.800, 0.720 and 0.607, and 1.000 whenever the needle is in the chunk",
     "s08_retrieve", "  512      14                0.587   0.720       1.000     0.323"),
    ("recall is 0.800, 0.720 and 0.607, and 1.000 whenever the needle is in the chunk",
     "s08_retrieve", " 1024      30                0.457   0.607       1.000     0.276"),
    ("from 6 chunks at 256 to 30 at 1\\,024", "s08_retrieve", " 1024      30"),
    ("Recall when the needle is missed is a guess, 0.268 to 0.323", "s08_retrieve", "0.323"),
    ("as the chunk about an ecosystem printed at the end is", "s08_retrieve",
     "a chunk chosen instead: \"able is an ecosystem's output"),
    ("Full attention reads 1.000 at 256 and 512 for both seeds, 0.833 and 1.000 at 1\\,024",
     "s09_harness", "full       1        1.000       1.000       0.833"),
    ("Full attention reads 1.000 at 256 and 512 for both seeds, 0.833 and 1.000 at 1\\,024",
     "s09_harness", "full       2        1.000       1.000       1.000"),
    ("the window and the state space read 0.253 to 0.257 everywhere", "s09_harness",
     "window     2        0.253       0.253       0.253"),
    ("the sparse design 0.360 and 0.363 at 512 only", "s09_harness",
     "sparse     2        0.243       0.360       0.287"),
    ("The runs take 104 to 344 laptop seconds", "s09_harness", "0.257          104"),
    ("The runs take 104 to 344 laptop seconds", "s09_harness", "1.000          344"),
    ("the last 128 tokens go from 0.257 to 1.000 and the sparse design from 0.363 to 0.993",
     "s10_leak_check", "truncated   0.257  1.000"),
    ("the last 128 tokens go from 0.257 to 1.000 and the sparse design from 0.363 to 0.993",
     "s10_leak_check", "sparse      0.363  0.993"),
    ("The window and the state space hardly move, 0.280 and 0.257", "s10_leak_check",
     "window      0.257  0.280"),
    ("The window and the state space hardly move, 0.280 and 0.257", "s10_leak_check",
     "ssm         0.257  0.257"),
    ("in all 300 documents", "s10_leak_check",
     "answer twice in 300 of 300 documents\n  answer in the last 128 tokens in 300 of 300"),
    ("loses the needle in 250 of 300 documents", "s11_mutants",
     "cut to 400 tokens:\n  needle lost in 250 of 300 documents"),
    ("The test documents pass; every broken copy fails", "s11_mutants", "the documents: pass"),
    ("recall 0.720 at 512, every miss the retriever's", "s08_retrieve", "0.720       1.000"),
]

MEASURED_PHRASES = [
    "Full attention: 0.85 laptop seconds a step, 399~MB at 512, and no step at 1\\,024 or "
    "2\\,048 within the limit",
    "The window: 0.27~s, 235 to 812~MB. Sparse: 0.36~s, fails at 2\\,048. The state space: "
    "0.59~s, 180 to 674~MB.",
    "at 512 one step of 16 documents adds 399~MB",
    "The window adds 417~MB at 1\\,024 and the state space 335",
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_phrases():
    for phrase in MEASURED_PHRASES:
        assert phrase in TEX, phrase
    assert (HERE / "steps" / "MEASURED.txt").read_text().split() == ["s09_harness", "s12_report"]
    report = (OUT / "s12_report.txt").read_text(encoding="utf8")
    for row in (r"full .*1\.000 1\.000 +[\d.]+ +\d+ MB +fails +fails",
                r"window .*0\.257 0\.253 +[\d.]+( +\d+ MB){3}",
                r"sparse .*0\.363 0\.360 +[\d.]+ +\d+ MB +\d+ MB +fails",
                r"ssm .*0\.257 0\.253 +[\d.]+( +\d+ MB){3}"):
        assert re.search(row, report), row


@pytest.mark.reference
def test_charts():
    rows = list(csv.DictReader(open(FIG / "lengths.csv")))
    assert [r["full"] for r in rows] == ["1.000", "1.000", "0.916"]
    assert [r["retrieve"] for r in rows] == ["0.800", "0.720", "0.607"]
    assert [r["truncate"] for r in rows] == ["0.220", "0.257", "0.253"]
    assert {r["window"] for r in rows} == {r["ssm"] for r in rows} == {"0.255"}
    cost = {r["design"]: r for r in csv.DictReader(open(FIG / "cost.csv"))}
    assert cost["full"]["recall"] == "1.000" and cost["sparse"]["recall"] == "0.361"
    assert set(cost) == {"full", "window", "sparse", "ssm"}


def test_derived_numbers():
    assert round(0.243 - 0.230, 3) == 0.013 and round(0.287 - 0.230, 3) == 0.057
    assert round(0.257 * 300) == 77 and round(0.253 * 300) == 76
    assert round(1 / 6 + 5 / 6 * 0.25, 3) == 0.375
    assert round(0.9904**379, 3) == 0.026
    assert round(0.85 / 0.27, 1) == 3.1  # about three times the window's seconds a step
    assert 2 * 64 - 2 == 126
    for phrase in ("by 0.013 and 0.057", "right on 77 and 76 documents of 300",
                   "$0.9904^{379} \\approx 0.026$", "about three times the window's seconds a step",
                   "the short model's 45-second run", "agree within 0.004"):
        assert phrase in TEX, phrase
