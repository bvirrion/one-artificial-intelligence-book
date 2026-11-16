"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / "parts/generative-media/16-voice-conversion.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/16-voice-conversion"

CLAIMS = [
    ("from 115\\,Hz (S1) to 230\\,Hz (S4)", "s01_speakers", "S4          230       1.18"),
    ("from 95 to 250\\,Hz and formant scales 0.92 to 1.22", "s01_speakers",
     "f0 95 to 250 Hz, formant scale 0.92 to 1.22"),
    ("206\\,272 parameters", "s02_embed", "206,272 parameters"),
    ("from 1.52 at step 300 to 0.55 at 1\\,200", "s02_embed", "1.52 at 300, 1.01 at 600"),
    ("1.5 minutes of one thread", "s02_embed", "trained in 1.5 min"),
    ("the highest S2 with S3", "s02_embed", "S2       0.06   0.97   0.57"),
    ("The equal error rate is 2.0\\,\\% at threshold 0.848", "s03_verify",
     "equal error rate 2.0% at threshold 0.848"),
    ("True pairs score 0.958 on average, false ones 0.073", "s03_verify",
     "same voice 0.958, different 0.073"),
    ("410\\,692 parameters", "s04_autoencoder", "content encoder 410,692 parameters"),
    ("from 0.087 at step 500 to 0.063 at 2\\,000", "s04_autoencoder", "L1 0.063 at 2000"),
    ("S6, never in training, to 0.073", "s04_autoencoder", "utterances of S6: L1 0.073"),
    ("score 0.960 against S5 and 0.189 against S2, and read at 29.2\\,\\%", "s05_convert",
     "S2 converted to S5            0.960      0.189    29.2%"),
    ("The cheat scores 0.984 and reads at 100\\,\\%", "s05_convert",
     "S5, one other sentence        0.984      0.205   100.0%"),
    ("S2 rebuilt as S2 already reads at 20.8\\,\\%", "s05_convert",
     "S2 rebuilt as S2              0.126      0.976    20.8%"),
    ("S2's sentences score 0.942 against S5 and 0.232 against S2", "s06_wide",
     "   16  S2 converted to S5            0.942      0.232    25.0%"),
    ("reads at 15.0\\,\\% WER against 20.8 at width 4", "s06_wide",
     "   16  S2 rebuilt as S2             -0.063      0.940    15.0%"),
    ("they read at 63.3\\,\\% WER against 29.2", "s07_narrow",
     "    1  S2 converted to S5            0.971      0.099    63.3%"),
    ("22.0\\,\\% at width 1, near chance; 57.5\\,\\% at width 4", "s08_probe", "    4    57.5%"),
    ("90.5\\,\\% at 8 and 97.0\\,\\% at 16", "s08_probe", "   16    97.0%"),
    ("0.680 at 4, 0.638 at 8 and 0.706 at 16", "s09_sweep",
     "   16   0.942   0.232    25.0%               0.706"),
    ("the product peaks at width 16, 0.706", "s09_sweep", "    4   0.960   0.189    29.2%               0.680"),
    ("score 0.815, and 0.347 against S2, and read at 50.8\\,\\%", "s10_unseen",
     "similarity to S6 0.815, to S2 0.347, WER 50.8%"),
    ("Eight utterances, 12.1\\,s", "s10_unseen", "S6 from 8 utterances, 12.1 s"),
    ("254 frames", "s11_consent", "done, 254 frames"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    emb = list(csv.DictReader(open(FIG / "embeddings.csv", encoding="utf8")))
    assert len(emb) == 72 and {r["speaker"] for r in emb} == {f"S{i}" for i in range(1, 7)}
    roc = list(csv.DictReader(open(FIG / "roc.csv", encoding="utf8")))
    assert len(roc) == 121 and float(roc[0]["true_accept"]) == 1.0
    sweep = list(csv.DictReader(open(FIG / "sweep.csv", encoding="utf8")))
    assert [r["probe"] for r in sweep] == ["22.0", "32.0", "57.5", "90.5", "97.0"]
    assert [r["wer"] for r in sweep] == ["63.3", "33.3", "29.2", "28.3", "25.0"]
