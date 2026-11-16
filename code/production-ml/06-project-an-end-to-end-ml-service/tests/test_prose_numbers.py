"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/06-project-an-end-to-end-ml-service.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/06-project-an-end-to-end-ml-service"
V1 = "registered v1: validation AUC 0.908, $502 per 1,000, threshold 0.26"
MUT = [("time zone", "time zone (chapter 3): FAIL, 711 failures"),
       ("leaky", "leaky window (chapter 2): FAIL, 720 failures"),
       ("version", "feature version (chapter 5): FAIL, 721 failures"),
       ("cents", "amounts in cents (chapter 4): FAIL, 721 failures")]

CLAIMS = [
    ("ACCEPTANCE FAILED: no service at http://127.0.0.1:38060 ([Errno 111] Connection refused)", "s01_acceptance",
     "ACCEPTANCE FAILED: no service at http://127.0.0.1:38060 ([Errno 111] Connection refused)"),
    ("56 orders before day~210 break the schema and none on day~270", "s02_pipeline",
     "rows breaking the schema before day 210: 56; on day 270: 0"),
    ("with their 13 features", "s02_pipeline", "card_declined_1h"),
    ("52 rows dropped, 118\\,067 orders trained on", "s03_train",
     "rows dropped by the schema: 52; trained on 118,067"),
    ("version~1 has a validation AUC of 0.908, costs \\$502 per 1\\,000 orders, and blocks above 0.26", "s03_train",
     V1),
    ("Production points at it", "s03_train", "production -> v1"),
    ("The service is up and serves version~1", "s04_service", "health: {'status': 'ok', 'version': 1}"),
    ("the first order of day~270 scores 0.0031 and is not blocked", "s04_service",
     "'score': 0.003110061026620437, 'block': False"),
    ("721 orders scored by version~1, 9 of them blocked", "s05_client", "721 orders scored by v1, 9 blocked"),
    ("the feature log has one line per order", "s05_client", "feature log: 721 lines"),
    ("The service is healthy and fails acceptance on 25 orders", "s06_stale",
     "ACCEPTANCE: FAIL, 25 failures; the first two:"),
    ("a fraud the batch path scores at 0.711 and the service at 0.0108", "s06_stale",
     "order 183360: served 0.010798329346345139, batch 0.7112772657342873"),
    ("Order 183\\,360, a fraud on a taken-over account, scores 0.711 in batch and 0.0108 served", "s06_stale",
     "order 183360: served 0.010798329346345139"),
    ("Served equals batch on all 721 orders", "s07_parity", "721 orders; served equals batch on 721"),
    ("the acceptance test passes", "s07_parity", "ACCEPTANCE: PASS"),
    ("Without a timeout the call is still waiting after 3 seconds", "s08_timeout",
     "no timeout: after 3 s, still waiting"),
    ("with a timeout of one second it raises \\texttt{TimeoutError}", "s08_timeout",
     "timeout of 1 s: TimeoutError: timed out"),
    ("the time zone on 711 orders, the leaky window on 720, the feature version on all 721, and the cents on all "
     "721, the first with a 422", "s10_mutants", "status 422, amount=5913.0 outside [1.64, 1339.87]"),
    ("The acceptance test passes; the run's fingerprint and the model's, over 721 served scores", "s11_green",
     "run fingerprint f6c66b464c18: model weights 67b1ed287bdb, 721 served scores"),
] + [(f"{a} of 721", "s10_mutants", line) for a, line in
     [("711", MUT[0][1]), ("720", MUT[1][1]), ("721", MUT[2][1]), ("721", MUT[3][1])]]

MEASURED = [  # the captured run of a MEASURED step: digits fixed until the next --measured capture
    ("p99 of 19.7\\,ms at 10 requests a second, 32.1\\,ms at 40 and 1\\,100.9\\,ms at 80; no request timed out",
     "s09_load", [" 10 requests/s: p50    7.8 ms, p99   19.7 ms, timed out 0",
                  " 40 requests/s: p50    8.6 ms, p99   32.1 ms, timed out 0",
                  " 80 requests/s: p50   19.5 ms, p99 1100.9 ms, timed out 0"]),
]
FIGCLAIMS = [
    ("the 99th percentile crosses the budget near 60 and is above a second at 80", "measured_load.csv",
     ["40,8.289,16.713,30.017,0", "60,9.201,21.884,69.263,0", "80,15.805,65.347,1034.232,0"]),
    ("The median barely moves until 70 requests a second", "measured_load.csv", ["70,10.485,26.403,57.563,0"]),
    ("One request takes about 6\\,ms when it is alone", "measured_parts.csv",
     ["4,whole request (score),6.271,7.548,9.536,6.401"]),
    ("a fixed cost of about 1.6\\,ms", "measured_model.csv", ["31,50,359.6,1.612,2.669,3.386,3.03"]),
]
ARITHMETIC = [
    ("Nine blocks in 721 orders is 1.25\\,\\%", round(100 * 9 / 721, 2) == 1.25),
    ("for the other 696", 721 - 25 == 696),
    ("yet 10 orders score the same", 721 - 711 == 10),
    ("would miss it about seven times in ten", round(math.comb(696, 10) / math.comb(721, 10), 1) == 0.7),
    ("on the 673 orders whose amount in cents", 673 + 48 == 721),
    ("one every 24 seconds", round(3600 / 153) == 24),
    ("the arrivals come every 12.5\\,ms on average", 1000 / 80 == 12.5),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "stem", "lines"), MEASURED)
def test_measured_claim(phrase, stem, lines):
    assert phrase in TEX, phrase
    text = (OUT / f"{stem}.txt").read_text(encoding="utf8").splitlines()
    for line in lines:
        assert line in text, line


@pytest.mark.parametrize(("phrase", "csv", "lines"), FIGCLAIMS)
def test_figure_claim(phrase, csv, lines):
    assert phrase in TEX, phrase
    text = (FIG / csv).read_text(encoding="utf8").splitlines()
    for line in lines:
        assert line in text, line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
