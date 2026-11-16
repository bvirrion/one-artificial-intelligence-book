"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "27-consent-and-synthetic-media-detection"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"

CLAIMS = [
    ("400 real and 400 fake clips of 0.96\\,s for training, 200 and 200 for testing", "s01_data",
     "train  400 real and 400 fake clips of 0.96 s"),
    ("SNR $-2.3$\\,dB, log-mel distance 2.00", "s01_data",
     "fake against real: SNR -2.3 dB, log-mel distance 2.00"),
    ("12.5\\,\\% sit at the floor of the log, digital silence; of the fakes', 0.0\\,\\%", "s01_data",
     "fake: 0.0% of log-mel cells at the floor"),
    ("12.5\\,\\% of their log-mel cells are exact digital silence", "s01_data",
     "real: 12.5% of log-mel cells at the floor"),
    ("Trained in 0.5\\,min. AUC 1.000; at a threshold of 0.5, recall 100.0\\,\\%", "s02_detector",
     "AUC 1.000  recall 100.0%  false positives 0.0%"),
    ("without 0--500\\,Hz, 0.999; without any other band, 1.000", "s03_what_it_sees",
     "without    0- 500 Hz  AUC 0.999"),
    ("0.738 on Griffin-Lim", "s04_new_generator", "griffin-lim  (never seen)  AUC 0.738"),
    ("chapter~11's vocoder, the plain vocoder before its GAN stage, and the speech codec all score"
     " 1.000", "s04_new_generator", "codec        (never seen)  AUC 1.000"),
    ("only 73.8\\,\\% of the time", "s04_new_generator", "AUC 0.738"),
    ("Trained on the GAN and plain vocoders in 0.6\\,min", "s06_retrain",
     "trained on gan and stft in 0.6 min"),
    ("0.759 on Griffin-Lim", "s06_retrain", "griffin-lim  (never seen)  AUC 0.759"),
    ("Griffin-Lim rises from 0.738 to 0.759", "s06_retrain", "AUC 0.759"),
    ("threshold 0.999, recall 99.0\\,\\%, no false positive in 200 real clips", "s05_base_rate",
     "gan: threshold 0.999, recall 99.0%, false positives 0 of 200 real clips; rate used 1.5%"),
    ("precision 98.51\\,\\% at one fake in 2, 40.00 at one in 100, 6.20 at one in 1\\,000, 0.66 at"
     " one in 10\\,000", "s05_base_rate", "one fake in 10,000:  precision   0.66%"),
    ("needs a threshold of 0.000, which flags 180 of 200 real clips; precision 52.38, 1.10, 0.11"
     " and 0.01\\,\\%", "s05_base_rate",
     "griffin-lim: threshold 0.000, recall 99.0%, false positives 180 of 200 real clips"),
    ("a precision of 6.20\\,\\%; at one in 10\\,000, 0.66\\,\\%", "s05_base_rate",
     "one fake in  1,000:  precision   6.20%"),
    ("flags 180 of 200 real clips, and its alarms are right 0.11\\,\\% of the time", "s05_base_rate",
     "one fake in  1,000:  precision   0.11%"),
    ("Sign steps at eps 0.30 (SNR 15.1\\,dB): every fake still flagged", "s07_attack",
     "sign  eps 0.30 x RMS (SNR  15.1 dB):  fakes flagged 100.0%,  AUC 1.000"),
    ("Adam at eps 0.01 (SNR 63.2\\,dB): every fake flagged; 0.03 (55.3\\,dB): 70.0\\,\\%; 0.10"
     " (46.4\\,dB): 17.5\\,\\%; 0.30 (38.5\\,dB): 7.5\\,\\%", "s07_attack",
     "adam  eps 0.30 x RMS (SNR  38.5 dB):  fakes flagged   7.5%,  AUC 1.000"),
    ("a change 15.1\\,dB below the speech", "s07_attack", "(SNR  15.1 dB)"),
    ("a change 46.4\\,dB below the speech", "s07_attack",
     "adam  eps 0.10 x RMS (SNR  46.4 dB):  fakes flagged  17.5%"),
    ("AUC 1.000 unchanged, after halving the gain, after resampling to 8\\,kHz and after a"
     " low-pass at 4\\,kHz; 0.985 after noise at 20\\,dB SNR; 0.527", "s08_laundering",
     "noise at 20 dB SNR   AUC 0.985"),
    ("takes the AUC to 0.527, chance", "s08_laundering", "codec round trip     AUC 0.527"),
    ("a sentence of 2.0\\,s is made", "s09_consent_registry",
     "S1 audiobook   made 2.0 s in S1: 'rimala tau muha sorio.'"),
    ("S1 for advertising, a use not listed: refused", "s09_consent_registry",
     "S1 advertising refused"),
    ("S2, whose record expired on 2026-06-30: refused", "s09_consent_registry",
     "S2 audiobook   refused: consent for S2"),
    ("speaks in S1 after the revocation, 2.1\\,s, and has made 2 clips", "s10_revocation",
     "after revocation: made 2.1 s in S1"),
    ("1 clip was made before the revocation", "s10_revocation", "clips made in S1 so far: 1"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert round(100 - 17.5, 1) == 82.5 and round(1 - 0.985, 3) == 0.015
    assert round(0.015 * 999 / 0.99) == 15 and abs(math.log(20) / 1e-3 - 3000) < 5
    assert (1 - 0.015) ** 200 > 0.048 and round(100 * 3 / 200, 1) == 1.5
    for phrase in ("lets 82.5\\,\\% of the fakes through", "costs 0.015",
                   "15 false alarms for every fake caught", "about 3\\,000 real clips",
                   "about one time in twenty"):
        assert phrase in TEX, phrase


def test_charts():
    roc = {r["fpr"]: r for r in csv.DictReader(open(FIG / "roc.csv", encoding="utf8"))}
    assert roc["0.00"]["gan"] == "1.000" and roc["0.00"]["codec"] == "1.000"
    assert roc["0.20"]["griffin"] == "0.505"
    rows = list(csv.DictReader(open(FIG / "precision.csv", encoding="utf8")))
    assert rows[0]["gan"] == "0.656" and rows[-1]["gan"] == "98.507"
    assert rows[-1]["griffin"] == "52.381"
    launder = {r["change"]: r["auc"] for r in csv.DictReader(open(FIG / "launder.csv",
                                                                  encoding="utf8"))}
    assert launder["codec round trip"] == "0.527" and launder["gain x 0.5"] == "1.000"
