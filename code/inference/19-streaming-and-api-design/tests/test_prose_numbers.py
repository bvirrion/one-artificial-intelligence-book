"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/19-streaming-and-api-design.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/19-streaming-and-api-design"

CLAIMS = [
    ("the body is 54 bytes, as announced", "s01_http", "Content-Length: 54"),
    ("six chunks of three and four bytes", "s02_chunked", "3\\r\\n\non \\r\\n"),
    ("the client reads 24 events and loses them", "s04_sse", "the client read 24 events:  'An interval"),
    ("the client's text is the engine's, paragraph break included", "s05_json",
     "the client read 24 events:  '\\n\\nAn interval"),
    ("\\emph{é} is tokens 195 and 169", "s06_split_char", "f|\\xc3|\\xa9|"),
    ("decoding 195 alone raises \\texttt{UnicodeDecodeError}", "s06_split_char", "can't decode byte 0xc3"),
    ("the fourth ends the answer", "s07_detok", "shown 'A|n| in|ter|v|al| is| a||||'"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def counts(step):
    return [[int(n) for n in re.findall(r"\b\d+\b", line)] for line in (OUT / f"{step}.txt").read_text(
        encoding="utf8").splitlines()[1:]]


def test_measured_structure():
    """Counts and verdicts, never the digits of a time."""
    s03 = (OUT / "s03_nagle.txt").read_text(encoding="utf8").split("TCP_NODELAY 1")
    nagle, nodelay = (float(re.search(r"answered in +([\d.]+) ms", part)[1]) for part in s03)
    assert nagle > 20 * nodelay and "waits 44\\,ms without TCP\\_NODELAY, against 0.08\\,ms" in TEX
    s08 = counts("s08_disconnect")
    assert s08[0] == [100, 100, 100] and s08[1][0] == 5 and s08[1][1] > 5 and s08[1][2] == 100
    assert "the gateway noticed after 7; the worker computed all 100 tokens" in TEX
    s10 = (OUT / "s10_cancel.txt").read_text(encoding="utf8").splitlines()
    left = [int(n) for n in re.findall(r"\b\d+\b", s10[3])]
    assert left[0] == 5 and 5 <= left[2] < 100 and f"{left[2]} output tokens" in s10[4]
    assert "The worker now computes 9 tokens for the client that left after 5, against 100" in TEX
    s11 = (OUT / "s11_usage.txt").read_text(encoding="utf8")
    sent, ends, worker = (int(n) for n in re.search(r"sent (\d+), from the end lines (\d+), computed by the "
                                                    r"worker (\d+)", s11).groups())
    assert sent < ends == worker and "499 against 521" in TEX and "undercounts by 22 tokens" in TEX
    s12 = (OUT / "s12_idempotency.txt").read_text(encoding="utf8").splitlines()
    assert "billed [100] output tokens" in s12[2] and re.search(r"billed \[\d+, 100\]", s12[1])
    assert "the 14 tokens of an execution that was cancelled" in TEX and "billed [14, 100]" in s12[1]


def test_figure_data():
    waste = list(csv.DictReader((FIG / "waste.csv").open()))
    assert [r["leave"] for r in waste][::2] == ["0", "10", "20", "30", "40", "50"]
    assert all(float(r["cancel"]) < float(r["none"]) / 10 for r in waste[1:])
    twenty = next(r for r in waste if r["leave"] == "20")
    assert abs(float(twenty["none"]) - 10) < 1 and "a fifth of users leaving wastes a tenth" in TEX
    nagle = list(csv.DictReader((FIG / "measured_nagle.csv").open()))
    assert len(nagle) == 50 and float(nagle[0]["nagle"]) < 5
    assert sorted(float(r["nagle"]) for r in nagle)[25] > 20 * sorted(float(r["nodelay"]) for r in nagle)[25]


def test_derived_numbers():
    assert len("18\r\n") + len('data: {"text": "\\n\\n"}\n\n') + 2 == 30 and 0x18 == 24
    assert "A token of two bytes costs 30 on the wire" in TEX and "0x18 = 24 bytes" in TEX
    assert 521 - 499 == 22 and 100 - 7 == 93 and "the remaining 93 tokens" in TEX
