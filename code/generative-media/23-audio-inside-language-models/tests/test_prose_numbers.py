"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "23-audio-inside-language-models"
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
    ("100 sentences of 3.0 words on average, 152.2\\,s in all", "s01_rates",
     "100 sentences, 152.2 s, 3.0 words each"),
    ("Text takes 10.5 letters or 7.0 of the assistant's tokens a second", "s01_rates",
     "assistant text tokens           7.0 a second"),
    ("codec frames 40.3 with one codebook and 161.2 with all four", "s01_rates",
     "codec frames x 4 codebooks    161.2 a second"),
    ("semantic units, repeats merged, 20.3", "s01_rates", "semantic units, merged         20.3"),
    ("the encoder's features, pooled, 12.5", "s01_rates", "encoder features, pooled       12.5"),
    ("Phoneme purity 56.4\\,\\%, against 13.0\\,\\%", "s02_semantic",
     "semantic units              64 units  phoneme purity  56.4%  speaker purity  28.2%"),
    ("13.0\\,\\% for always naming the commonest label, silence", "s02_semantic",
     "the commonest label, 'sil', is 13.0% of them"),
    ("The codec uses 63, 64, 64 and 64 codes", "s03_acoustic", "[63, 64, 64, 64]"),
    ("The first codebook's codes: phoneme purity 58.4\\,\\%, speaker purity 42.6\\,\\%", "s03_acoustic",
     "codebook 1    60 units  phoneme purity  58.4%  speaker purity  42.6%"),
    ("The second: 36.8 and 39.2", "s03_acoustic", "phoneme purity  36.8%  speaker purity  39.2%"),
    ("Untrained: phoneme 41.4\\,\\%, speaker 30.3, loudness 35.9", "s04_untrained",
     "untrained                   64 units  phoneme purity  41.4%  speaker purity  30.3%"),
    ("Trained: phoneme purity 56.4\\,\\%, speaker 28.2, loudness 34.8", "s04_untrained",
     "loudness purity  34.8%"),
    ("loudness 35.9", "s04_untrained", "loudness purity  35.9%"),
    ("Units: 32.5 positions a sentence, count 76.3\\,\\%, question 73.3, first word 14.7", "s05_speech_in",
     "32.5 positions  5.9 min  count  76.3%  question  73.3%  first word  14.7%"),
    ("Features: 19.9 positions, 75.7, 73.7 and 16.3", "s05_speech_in",
     "count  75.7%  question  73.7%  first word  16.3%"),
    ("Codec tokens: 64.0 positions, 77.0, 74.0 and 0.7", "s05_speech_in",
     "count  77.0%  question  74.0%  first word   0.7%"),
    ("On 750 sentences, units: count 72.0\\,\\%, question 64.0, first word 8.7", "s06_data",
     "count  72.0%  question  64.0%  first word   8.7%"),
    ("Features: 72.0, 68.7 and 17.0", "s06_data", "count  72.0%  question  68.7%  first word  17.0%"),
    ("for only 58.3\\,\\% of the sentences with units and 63.3\\,\\% with codec tokens", "s07_speaker",
     "codec  same in the 5 training voices: count  63.3%, question 100.0%, first word   0.0%"),
    ("the count is right for 71.7\\,\\% with units and 68.3\\,\\% with codec tokens", "s07_speaker",
     "S5  76.7%  S6  71.7%"),
    ("68.3\\,\\% with codec tokens", "s07_speaker", "S5  80.0%  S6  68.3%"),
    ("With one codebook a question needs 81.0 positions on average, 116 at most", "s08_flatten",
     "81.0 positions on average,  116 at most; 100.0% fit in 128"),
    ("With four flattened, 273.2 on average and 413 at most; 0.3\\,\\% fit", "s08_flatten",
     "273.2 positions on average,  413 at most;   0.3% fit in 128; a window of 128 keeps  46.8%"),
    ("The recogniser gets 0.6\\,\\% of the phonemes wrong on the sound", "s09_speech_out",
     "the sound                      phoneme error rate   0.6%"),
    ("Read off the units, 47.0\\,\\% are wrong; spoken and recognised, 45.4", "s09_speech_out",
     "units -> phonemes -> speech    phoneme error rate  45.4%"),
    ("The 64 units name 16 labels", "s09_speech_out", "64 units, read as 16 labels"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert round(20.3 / 7.0, 1) == 2.9 and round(161.2 / 7.0) == 23
    assert round(42.6 - 20, 1) == 22.6 and round(28.2 - 20, 1) == 8.2
    assert round(56.4 - 41.4, 1) == 15.0 and round(71.7 - 68.3, 1) == 3.4
    assert round(100 * (0.7 * 0.3 / 60) ** 0.5) == 6 and round(116.7 / 26.5, 1) == 4.4
    for phrase in ("23 times", "nearly three times", "15 points", "4.4 times"):
        assert phrase in TEX


def test_charts():
    rows = {r["tokens"]: r for r in csv.DictReader(open(FIG / "purity.csv", encoding="utf8"))}
    assert rows["units"]["phoneme"] == "56.4" and rows["codebook 1"]["speaker"] == "42.6"
    assert rows["untrained"]["phoneme"] == "41.4"
    rates = {r["route"]: r["per_second"] for r in csv.DictReader(open(FIG / "rates.csv",
                                                                      encoding="utf8"))}
    assert rates["codec 4 books"] == "161.2" and rates["text tokens"] == "7.0"
