"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import csv
import json
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/17-deploying-a-model.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/17-deploying-a-model"

CLAIMS = [
    ("The old tokeniser compresses the text as well, 1.73 characters a token", "s02_skew",
     "last month's       1.73 characters a token, no error"),
    ("Only 14 of the 256 merges have the same id in both", "s02_skew", "merges at the same id in both: 14 of 256"),
    ("Its loss is 6.37 nats a token", "s02_skew", "loss 6.368"),
    ("against 2.30 with its own tokeniser", "s02_skew", "loss 2.302"),
    ("last month's stops the start with the two digests", "s03_manifest_check",
     "ValueError: refusing to serve v2: tokenizer a508710c1126, released bab1293a2d47"),
    ("It catches the drop 20\\,\\% of the time", "s08_small_sample",
     "          1%     10 min                6               20%              8.4%"),
    ("A 1\\,\\% canary for ten minutes sees six requests", "s08_small_sample", "     10 min                6"),
    ("484 requests in each", "s08_small_sample", "484 requests in each"),
    ("v1's cache holds the first", "s10_sessions", "turn 3 on v1: ' the quote.\\n\\nA'; 1 of 2 prompt blocks"),
    ("v2's cache holds nothing of the session at all", "s10_sessions", "0 of 2 prompt blocks from its cache"),
    ("The third turn's prompt, 43 tokens", "s10_sessions", "the history so far, 43 tokens"),
    ("costs \\$234 per million requests", "s11_old_versions", "v4         80%       54        98,550"
     "                234.38"),
    ("the one that carries 1\\,\\% costs \\$694", "s11_old_versions", "694.44"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_s08_columns_as_the_prose_reads_them():
    rows = [line.split() for line in (OUT / "s08_small_sample.txt").read_text(encoding="utf8").splitlines()[2:11]]
    got = {(r[0], int(r[1])): (float(r[4].rstrip("%")), float(r[5].rstrip("%"))) for r in rows}
    assert got[("5%", 60)][0] > 50 and got[("25%", 10)][0] > 50 and got[("1%", 360)][0] > 50
    assert got[("1%", 10)][0] < 25 and all(4.0 < v[1] < 9.0 for v in got.values())
    assert "It takes a 5\\,\\% canary an hour, or a 25\\,\\% canary ten minutes" in TEX


def test_derived_numbers():
    assert round(math.log(512), 2) == 6.24 and "$\\ln 512 = 6.24$" in TEX
    assert math.ceil(400 / 6) == 67 and "the peak needs 67 workers" in TEX
    assert round(125925 / 122275 - 1, 2) == 0.03 and "All four cost 3\\,\\% more" in TEX
    assert round(694.44 / 234.38) == 3


def test_manifests_differ_where_the_text_says():
    lines = (OUT / "s01_artefact.txt").read_text(encoding="utf8").splitlines()
    v1, v2 = json.loads(lines[2]), json.loads(lines[3])
    assert {k for k in v1 if v1[k] != v2[k]} == {"version", "tier", "weights", "config", "probe"}
    assert "share their tokeniser, engine and sampler" in TEX


def test_measured_structure():
    """Counts and verdicts, never the digits of a time."""
    s04 = (OUT / "s04_all_at_once.txt").read_text(encoding="utf8")
    assert "484 requests: served 422, lost 62 (62 could not connect, 0 cut mid-answer)" in s04
    assert "every request of those seconds fails to connect: 62 of 484" in TEX
    s05 = (OUT / "s05_rolling.txt").read_text(encoding="utf8")
    assert "lost 0" in s05 and "Nothing is lost" in TEX
    s06 = (OUT / "s06_canary.txt").read_text(encoding="utf8")
    s07 = (OUT / "s07_bad_canary.txt").read_text(encoding="utf8")
    assert "v2, v2: as released" not in s06 and "probe of engine 1, v2: as released" in s06
    assert "probe of engine 1, v2: NOT as released" in s07
    for text in (s06, s07):
        assert "v2 :  39 requests, 0 errors" in text and "lost 0" in text
    assert "v2 takes 39 requests" in TEX and "39 requests, no error" in TEX
    s09 = (OUT / "s09_rollback.txt").read_text(encoding="utf8")
    assert "probe of engine 1, v2: NOT as released" in s09 and "rolled back" in s09


def test_figure_data():
    rows = list(csv.DictReader((FIG / "measured_canary.csv").open()))
    assert len(rows) == 12 and all(r["good_v2"] == "nan" for r in rows[:2])
    det = list(csv.DictReader((FIG / "detection.csv").open()))
    for a, b in zip(det, det[1:], strict=False):
        assert float(b["share25"]) >= float(a["share25"]) - 0.02  # more time, more detections
    assert all(float(r["share25"]) >= float(r["share1"]) for r in det)
