"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "19-project-a-small-text-to-speech-model"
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
    ("becomes 23 ids, from the start mark to the full stop, and 193 frames", "s02_frontend",
     "193 in all"),
    ("The table holds 21 symbols", "s02_frontend", "vocabulary of 21"),
    ("The model has 509\\,321 parameters", "s04_run", "509,321 parameters"),
    ("The frame loss falls from 0.246 at step 200 to 0.147 at step 1\\,400", "s04_run",
     "1400        0.147           0.007"),
    ("the duration loss is down to 0.012 by step 200", "s04_run", " 200        0.246           0.012"),
    ("The recogniser hears \\emph{mi men esovu rinovuh}", "s05_join", "hears 'mi men esovu rinovuh'"),
    ("the recogniser hears \\emph{nia asoa vua io vufa}", "s05_join", "'nia asoa vua io vufa'"),
    ("$-30.8$ against $-22.6$\\,dBFS", "s05_join", "RMS -30.8 dBFS against -22.6"),
    ("The originals read at 11.7\\,\\% WER", "s06_accept", "originals said by S3: WER 11.7%"),
    ("The synthesised sentences read at 79.2\\,\\%, 67.5 points worse", "s06_accept",
     "WER over the originals (points)            67.500"),
    ("the speaker score is $-0.097$ against 0.85", "s06_accept", "speaker score against S3"
     "                   -0.097"),
    ("the fine detail is 0.281", "s06_accept", "fine detail / the originals'                0.281"),
    ("unseen words read at 83.3\\,\\%", "s06_accept", "WER on unseen words (%)                    83.333"),
    ("Their own log-mel through the vocoder: 60.0\\,\\% and $-0.127$", "s07_stages",
     "original log-mel -> vocoder      60.0   -0.127"),
    ("The model's frames, read directly: 38.3\\,\\% and 0.724", "s07_stages",
     "model's frames, no vocoder       38.3    0.724"),
    ("The model's frames through the vocoder: 79.2\\,\\% and $-0.097$", "s07_stages",
     "model's frames -> vocoder        79.2   -0.097"),
    ("with a speaker score of 0.969", "s07_stages", "original sound                   11.7    0.969"),
    ("With the sorted table, 100.0\\,\\%", "s08_bug", "table changed  WER on the frames 100.0%"),
    ("from 0.275 to 0.380", "s08_bug", "fine detail 0.380"),
    ("the round trip reads at 40.0\\,\\% WER", "s09_bug_test", "round-trip WER  40.0%  pass"),
    ("Twelve-word sentences read at 85.8\\,\\% WER off the frames, against 22.5\\,\\%", "s10_limits",
     "12 words: WER 85.8% (originals 22.5%)"),
    ("the synthesised sentences rise 15.8 and 12.5\\,\\%", "s10_limits",
     "statements pitch at the end: +12.5% synthesised, -2.6% original vocoded, -5.2% original"),
    ("through the vocoder those become $+2.8$", "s10_limits",
     "+15.8% synthesised, +2.8% original vocoded, +19.4% original"),
    ("The mean voice scores 0.572 against S6, $-0.301$ against S1 and $-0.097$ against S3",
     "s10_limits", "the mean voice against S1's centroid: -0.301"),
    ("The cache holds 548 clips, 59.9\\,min, 100 characters", "s11_real_row",
     "548 clips, 59.9 min, 100 characters a clip"),
    ("in 38 distinct characters against our table's 21 tokens", "s11_real_row",
     "38 distinct characters, against 21 tokens"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "speakers.csv", encoding="utf8")))
    for r in rows:
        assert float(r["wer_original"]) < float(r["wer_frames"]) < float(r["wer_vocoder"])
    assert min(float(r["wer_vocoder"]) for r in rows) == 75.0
    assert max(float(r["wer_vocoder"]) for r in rows) == 97.5
    curves = list(csv.DictReader(open(FIG / "curves.csv", encoding="utf8")))
    assert curves[0]["frame"] == "0.4697" and curves[-1]["frame"] == "0.1332"
    assert curves[0]["duration"] == "0.2335" and curves[1]["duration"] == "0.0116"
