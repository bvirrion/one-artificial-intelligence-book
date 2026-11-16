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
        (ROOT / "parts/generative-media/17-real-time-voice.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/generative-media/17-real-time-voice"

CLAIMS = [
    ("The endpoint waits 0.804\\,s", "s01_cascade", "wait for 800 ms of silence    0.804 s"),
    ("96.1\\,\\% of the delay", "s02_budget", "endpoint        0.802    96.1%"),
    ("Read whole, the turns have a WER of 21.9\\,\\%; in chunks of 160\\,ms, 60.0\\,\\%",
     "s03_streaming_asr", "chunks of 160 ms: WER 60.0%"),
    ("a lookahead of 320\\,ms gives 24.4\\,\\% at 0.406\\,s", "s04_chunk_sweep",
     "     160            320    24.4%"),
    ("from 76.2\\,\\% at 80\\,ms to 32.5\\,\\% at 640\\,ms", "s04_chunk_sweep",
     "     640              0    32.5%"),
    ("0.0925 within 5\\,ms of a join", "s07_vocoder_chunks", "             0             0.0925"),
    ("cuts off all 40", "s05_endpoint", "       200   pausing    40/40"),
    ("The system stops 49\\,ms after the user's first sound on average, 100\\,ms at most",
     "s08_barge_in", "stop latency: mean 49 ms, max 100 ms"),
    ("with a double-talk hold, none and 39 of 40, 33\\,ms", "s09_echo",
     "NLMS, kept, hold           0/40               39/40              33"),
    ("still fires on 39 of 40 and hears 5 real barge-ins", "s09_echo",
     "NLMS, new                 39/40                5/40"),
    ("423\\,ms with the 300-ms rule", "s10_full_duplex",
     "          300          0/20               20/20        423          0.33"),
    ("The back-channel lasts 0.26\\,s of sound", "s10_full_duplex", "'ma': 0.26 s of sound"),
    ("but 50 of the 200 users cut off", "s11_tail", "streaming, 500"),
    ("the endpoint wait dominates it, 97.7\\,\\% of the delay", "s11_tail", "97.7%   assistant"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_charts():
    rows = list(csv.DictReader(open(FIG / "chunks.csv", encoding="utf8")))
    assert [r["wer"] for r in rows] == ["76.2", "60.0", "38.1", "32.5", "38.8", "24.4", "21.9"]
    assert [int(r["delay_ms"]) for r in rows] == [40, 80, 160, 320, 240, 400, 720]
