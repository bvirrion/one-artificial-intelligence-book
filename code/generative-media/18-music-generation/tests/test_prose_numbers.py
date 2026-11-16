"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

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
        (ROOT / "parts/generative-media/18-music-generation.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/18-music-generation"

CLAIMS = [
    ("2\\,000 tunes have 16.5 notes on average, from 12 to 22", "s01_grammar", "16.5"),
    ("4.10\\,s, 65\\,600 samples", "s02_render", "65,600 samples"),
    ("A tune is 51.4 tokens on average", "s03_events", "51.4"),
    ("the loss falls from 0.79 at step 1\\,000 to 0.47 at 5\\,000", "s04_symbolic_lm",
     "loss 0.79 at 1000, 0.64 at 2000, 0.59 at 3000, 0.51 at 4000, 0.47 at 5000"),
    ("80.0\\,\\% stay in one key, 50.0\\,\\% keep the beat, 69.0\\,\\% end on the tonic, and "
     "38.0\\,\\% pass all three", "s05_music_tests",
     "events model        80.0%   50.0%    69.0%     38.0%"),
    ("96.5\\,\\% are well formed", "s05_music_tests", "well formed: 96.5%"),
    ("passes 73.7\\,\\% before token 128 and 6.2\\,\\% after, where it completes only 16 tunes",
     "s06_relative", "rotary       128-287        16    25.0%    6.2%    25.0%      6.2%"),
    ("it passes 81.7\\,\\% and 81.4\\,\\%", "s06_relative",
     "rotary/128   128-287        43    90.7%   88.4%    83.7%     81.4%"),
    ("52.5\\,\\% of the tunes that start before token 128", "s06_relative",
     "absolute     0-127          61    78.7%   60.7%    70.5%     52.5%"),
    ("The partials land 0.91 to 0.93 semitones", "s07_codec", "0.91 semi                 100%"),
    ("the mean error is 0.93 semitones", "s07_codec",
     "        4     0.96     0.93 semi                 100%               0%"),
    ("3\\,\\% of their partials", "s07_codec", "0.01 semi, 3% on a multiple of 40 Hz"),
    ("60 to 64 by step 1\\,400", "s08_dead_codes", "1400    [60, 64, 64, 64]        [1, 1, 1, 1]"),
    ("its log-spectral error is 20.4\\,dB against 17.4", "s08_dead_codes",
     "plain: log-spectral error 20.4 dB"),
    ("repeats its shape in bar 2 in 16 of 100 continuations, and 36.0\\,\\% pass", "s11_condition",
     "held-out first bars  bar 2 repeats bar 1's shape:  16/100; all three tests  36.0%"),
    ("it repeats the shape in none of 100, and 7.0\\,\\% pass", "s11_condition",
     "rhythm 3-3-2         bar 2 repeats bar 1's shape:   0/100; all three tests   7.0%"),
    ("37 of 50 samples are exact copies, 3.1 edits", "s12_memorise",
     "    20 tunes   37/50                       3.1             74.0%"),
    ("16.7 edits away on average, and 34.0\\,\\% pass", "s12_memorise",
     " 4,000 tunes    0/50                      16.7             34.0%"),
    ("38.6\\,\\% of the onsets of its clips fall on the eighth-note grid; 27.5\\,\\%",
     "s09_audio_lm", "key 27.5%, beat 0.0%, cadence 0.0%, all three 0.0%"),
    ("pass the key test 27.5 and 20.0\\,\\% of the time", "s10_compare",
     "audio_big model                878,848       160   20.0%   0.0%    0.0%     0.0%"),
    ("The 40 held-out tunes through the codec pass the key test 27.5", "s10_compare",
     "grammar, through the codec           -       160   27.5%   0.0%    0.0%     0.0%"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "spectrum.csv", encoding="utf8")))
    top = {k: int(max(rows, key=lambda r: float(r[k]))["hz"]) for k in ("original", "codec")}
    assert top == {"original": 392, "codec": 400}
    roll = list(csv.DictReader(open(FIG / "pianoroll.csv", encoding="utf8")))
    assert max(int(r["end"]) for r in roll if r["which"] == "training") == 32
    assert max(int(r["end"]) for r in roll if r["which"] == "generated") > 32
    tests = {r["model"]: r for r in csv.DictReader(open(FIG / "tests.csv", encoding="utf8"))}
    assert tests["events"]["beat"] == "50.0" and tests["audio_big"]["beat"] == "0.0"
    assert tests["codec"]["key"] == "27.5" and tests["audio"]["key"] == "27.5"
