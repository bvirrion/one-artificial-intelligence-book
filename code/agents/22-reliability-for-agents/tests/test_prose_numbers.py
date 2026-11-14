"""Each number chapter 22's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("six calls, six effects", "s01_effects", "the service's log of effects"),
    ("\\texttt{charge no.~2}", "s02_timeout", "first result: charge no. 2: inv-0001"),
    ("1\\,076 effects are done again, about one a run", "s02_timeout",
     "1076 effects repeated, 1.08 a run"),
    ("The tool sends the same seven requests as before", "s03_key", "requests sent 7 for 6"),
    ("got back the first reply, \\texttt{charge no.~1}", "s03_key",
     "first result: charge no. 1: inv-0001"),
    ("Over the same 1\\,000 runs nothing is done twice", "s03_key", ": 0 effects repeated"),
    ("saves a seventh key for six calls", "s04_key_wrong", "keys the service saved: 7 for 6"),
    ("625 numbers of Python's generator", "s05_state", "random state: 625 numbers"),
    ("the transcript grows by about 400 bytes a step", "s05_state",
     "9379, 9733, 10161, 10515, 10923, 11277"),
    ("the run redoes 141 steps", "s06_resume", "from nothing       no            141"),
    ("From the state, one step is redone", "s06_resume", "from the state     no              1 "
     "                1"),
    ("26 of the 30 receipts left", "s06_resume", "state, no rng      yes             1         "
     "        0                               26"),
    ("steps 165 and 61, each a charge whose reply was lost, 10.8 seconds", "s07_trace",
     "step 165   12.6 s: model 1.8 s; tool:charge 10.8 s"),
    ("Model calls take 262.1 of the 342.9 seconds", "s07_trace",
     "342.9 s; model calls 262.1 s"),
    ("to 2.1 at step 199", "s07_trace", "step 199    2.5 s: model 2.1 s"),
    ("here 401 spans a run", "s07_trace", "201 steps, 401 spans"),
    ("the model is not called once", "s08_replay", "the replay: 11 steps, the model called 0"),
    ("the replay stops after two steps with a \\texttt{KeyError}", "s09_divergence",
     "the replay: 2 steps, policy_error (KeyError)"),
    ("the replay goes to the end", "s09_divergence", "the replay: 11 steps, answer"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_trace_figure():
    with open(ROOT / "figdata/agents" / HERE.name / "trace.csv", encoding="utf8") as f:
        rows = {int(r["step"]): r for r in csv.DictReader(f)}
    tall = sorted(rows, key=lambda s: -float(rows[s]["tool"]))[:2]
    assert sorted(tall) == [61, 165]
    assert rows[1]["model"] == "0.5" and round(float(rows[199]["model"]), 1) == 2.1


def test_derived():
    assert 141 == 71 + 70  # charges and receipts redone from nothing
    assert round((11277 - 9379) / 5) == 380  # bytes a step, "about 400"
    assert 100 - 70 == 30  # receipts left after step 141
