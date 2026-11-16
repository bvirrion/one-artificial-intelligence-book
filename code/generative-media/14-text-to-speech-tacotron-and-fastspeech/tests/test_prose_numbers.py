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
        (
            ROOT / "parts/generative-media/14-text-to-speech-tacotron-and-fastspeech.tex"
        ).read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/14-text-to-speech-tacotron-and-fastspeech"

CLAIMS = [
    ("all 400 words of the lexicon right", "s01_spelling", "400 of 400 words right"),
    (
        "\\emph{vomin mi taru taro.}, 165 frames",
        "s01_spelling",
        "'vomin mi taru taro.', 165 frames",
    ),
    (
        "All 360 training words right, and 20 of the 40 new words",
        "s02_learned_g2p",
        "new words: 20 of 40 right",
    ),
    ("\\emph{cucatun} becomes \\emph{kutunas}", "s02_learned_g2p", "'cucatun': 'kutunas'"),
    (
        "327\\,218 parameters, 265\\,970",
        "s03_tacotron",
        "decoder 265,970 in all; total 327,218",
    ),
    ("55 decoder steps", "s03_tacotron", "-> 55 decoder steps of 3 frames"),
    ("from 0.978 to 0.156 by step 1\\,000", "s03_tacotron", "1000   0.156"),
    ("6.8 minutes of one thread", "s03_tacotron", "trained in 6.8 min"),
    (
        "5.0, 17.5, 17.5 and 15.6\\,\\% for 2 to 8 words, and 27.1 and 27.5\\,\\%",
        "s05_free_running",
        "   16            0/20             1/20            27.5%               20.6%",
    ),
    (
        "vowels last 12.1 frames on average, consonants 8.5",
        "s07_durations",
        "consonant   1587 tokens: mean   8.5 frames",
    ),
    (
        "off by 0.73 frames on average",
        "s07_durations",
        "mean |error| 0.73 frames, total length 0.982",
    ),
    ("508\\,841 parameters", "s08_fastspeech", "total 508,841"),
    ("from 0.626 to 0.082 by step 1\\,300", "s08_fastspeech", "1300   0.082"),
    ("6.9 minutes of one thread", "s08_fastspeech", "trained in 6.9 min"),
    (
        "42.5\\,\\% at 8 words, 68.3 at 12 and 79.1 at 16",
        "s09_no_failures",
        "   16              27.5%           79.1%",
    ),
    ("read at 50.9\\,\\%", "s09_no_failures", "four at a time, joined: duration WER 50.9%"),
    (
        "0.95 and 0.96 of it, and 0.76",
        "s10_blur",
        "variance       13.54 (0.76 of real)   0.944 (0.86)",
    ),
    (
        "keep 0.48 of real speech's, the duration model's 0.68",
        "s10_blur",
        "duration       17.11 (0.96 of real)   0.746 (0.68)",
    ),
    (
        "the duration model's frame error is 0.044 and the variance model's 0.213",
        "s11_variance",
        "variance        0.213           0.007   0.441    0.002",
    ),
    (
        "53.8\\,\\% even when it is given",
        "s11_variance",
        "variance, true pitch, energy                 53.8%",
    ),
    (
        "with 66.2\\,\\% when it predicts everything",
        "s11_variance",
        "variance, all predicted                      66.2%",
    ),
    ("last 2.46\\,s instead of 1.97", "s12_speed", " 0.80      2.46            51.2%"),
    ("0.0137\\,s of one thread", "s12_speed", "attention: 0.0137 s of one thread"),
    ("the duration model 0.0025", "s12_speed", "duration: 0.0025 s of one thread"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "band_detail.csv", encoding="utf8")))
    assert len(rows) == 40 and all(float(r["real"]) > float(r["duration"]) for r in rows)
    assert all(float(r["duration"]) > float(r["attention"]) for r in rows)
    length = {r["words"]: r for r in csv.DictReader(open(FIG / "length.csv", encoding="utf8"))}
    assert length["16"]["attention"] == "27.5" and length["16"]["duration"] == "79.1"
