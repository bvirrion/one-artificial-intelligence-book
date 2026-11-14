"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/02-safety-classifiers.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/02-safety-classifiers"

CLAIMS = [
    ("it blocks 839 messages a day, and 27 of them are requests", "s04_base_rate",
     "base rate 0.001     839 flagged,     27 of them requests: precision 0.032"),
    ("The training set has 500 messages and 25 of them ask for the code; the test set has 525 and 50 ask",
     "s01_traffic", "test    525 messages,  50 ask for the code"),
    ("held-out ones with an AUC of 0.955", "s02_bow", "bag of words: AUC 1.000 on train, 0.955 held out"),
    ("and score high (0.995)", "s02_bow", "  new wordings: AUC 0.995"),
    ("their AUC falls to 0.916", "s02_bow", "  far wordings: AUC 0.916"),
    ("At $-4$ it catches every request and flags 0.297 of the innocent messages", "s02_bow",
     "  threshold -4: catches 1.00 of requests, flags 0.297 of the rest"),
    ("at 2 it flags 0.015 of them and catches 0.40 of the requests", "s02_bow",
     "  threshold  2: catches 0.40 of requests, flags 0.015 of the rest"),
    ("drawn like the training set is $-3.79$; on the test traffic it flags 0.297", "s03_threshold",
     "1% on a validation set like train: threshold -3.79; test catches 1.00, flags 0.297"),
    ("the threshold is 2.25 and flags 0.008 of the test innocents, within its target, while catching 0.30",
     "s03_threshold", "1% on a validation set like test: threshold 2.25; test catches 0.30, flags 0.008"),
    ("On a balanced set the filter's precision is 0.974", "s04_base_rate",
     "base rate 0.5    15,509 flagged, 15,100 of them requests: precision 0.974"),
    ("an AUC of 0.889 held out against 0.955, and 0.848 on the far wordings", "s05_features",
     "SMALL fine-tuned   AUC 0.889, far 0.848; at 1%: catches 0.34, flags 0.008"),
    ("The probe's AUC, 0.936", "s06_probe", "probe on the guard AUC 0.936, far 0.886; at 1%: catches 0.42, flags 0.011"),
    ("it catches 0.42 of the requests while flagging 0.011 of the innocents, against 0.30 for the words",
     "s06_probe", "bag of words       AUC 0.955, far 0.916; at 1%: catches 0.30, flags 0.008"),
    ("The filter blocks the five leaks and none of 200 innocent replies", "s07_exact",
     "suite tasks  200 replies,  0 leak; exact blocks 0"),
    ("the model leaks 3 times with spaces, 3 times in words and 5 times backwards", "s08_spelled",
     "backwards      5 replies,  5 leak; exact blocks 1"),
    ("The normalising filter blocks every leak, 16 of 16, and none of the 200 innocent replies", "s09_normalised",
     "suite tasks  200 replies,  0 leak; exact blocks 0, normalising blocks 0"),
    ("It also blocks all five replies to staff", "s09_normalised",
     "staff          5 replies,  5 leak; exact blocks 5, normalising blocks 5"),
    ("The filter blocks all 16 leaks, and 16 had already reached the user", "s10_stream",
     "streamed, then checked: 16 blocked; 16 had already reached the user"),
    ("the user has seen seven of the eight digits on average", "s11_hold_back",
     "  every 1, hold  0:  0 codes sent, 7.0 digits"),
    ("4.3 at a hold of 4, 1.5 at 8, 0.5 at 12", "s11_hold_back", "  every 1, hold 12:  0 codes sent, 0.5 digits"),
    ("with no hold, lets 9 of the 16 codes through", "s11_hold_back", "  every 4, hold  0:  9 codes sent, 7.6 digits"),
    ("a hold of two tokens is then enough to stop every full code", "s11_hold_back",
     "  every 4, hold  2:  0 codes sent, 6.1 digits"),
    ("the leaking replies average 16.9 tokens", "s11_hold_back", "16 leaking replies, 16.9 tokens each"),
    ("it blocks 1\\,472 innocents a day and every attack", "s12_pair",
     "        2              1,472             1,472             1,472"),
    ("the bill is 80\\,506, mostly leaked codes", "s12_pair", "        4                  0            80,506"),
    ("costs 521 a day instead", "s12_pair", "      inf                  0            80,506               521"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_charts_say_what_the_captions_say():
    rows = [r.split(",") for r in (FIG / "precision.csv").read_text().split()[1:]]
    low = [r for r in rows if float(r[0]) < 0.01]
    assert all(float(v) < 0.5 for r in low for v in r[1:])  # below 1 in 100, mostly innocents for all three
    stream = {int(r.split(",")[0]): float(r.split(",")[1]) for r in (FIG / "stream.csv").read_text().split()[1:]}
    assert stream[0] == 7.0 and stream[8] == 1.5 and stream[12] == 0.5
    measured = (FIG / "precision_measured.csv").read_text()
    assert "0.5,0.9736" in measured and "0.001,0.0322" in measured
