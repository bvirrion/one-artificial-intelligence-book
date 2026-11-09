"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. Step times are quoted from the captures named in
MEASURED.txt and checked as phrases only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/24-chat-templates-and-special-tokens.tex").read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/24-chat-templates-and-special-tokens"

CLAIMS = [
    ("the 16 together get a probability of $1.39 \\times 10^{-6}$ on average and $1.60 \\times"
     " 10^{-4}$ at most", "s01_ids", "mean 1.39e-06, largest 1.60e-04"),
    ("\\texttt{decode([516])} raises \\texttt{KeyError: 516}", "s01_ids",
     "frozen tokeniser, decode([516]): KeyError 516"),
    ("the model has 528 rows", "s01_ids", "the frozen tokeniser has 512 ids; the model has 528 rows"),
    ("The string \\texttt{<|user|>} is six ordinary ids; the role token is one id, 514", "s02_tokenizer",
     "6 ordinary ids"),
    ("The string \\texttt{<|user|>} is six ordinary ids; the role token is one id, 514", "s02_tokenizer",
     "encode_special('user') -> 514"),
    ("Three messages are 24 ids, seven of them special", "s03_render", "24 ids:"),
    ("All 1\\,000 dialogues come back as they went in", "s04_parse",
     "round trip, parse(render(d)) == d: 1000 of 1000 dialogues"),
    ("in 80 seconds: 0.996 of the replies are right", "s05_task", "laptop 80 s"),
    ("in 80 seconds: 0.996 of the replies are right", "s05_task",
     "accuracy 0.996 (repeat 1.000, add 0.992); stopped 1.000"),
    ("The loss stops near 0.27", "s05_task", "1500 0.274"),
    ("goes on until the step's own limit of 200 tokens stops it", "s06_no_end",
     "wrote 200 tokens in"),
    ("none of the replies ends, and 436 begin with the right answer", "s06_no_end",
     "512 dialogues, 16 tokens each: 0 wrote <|end|>; 436 begin with the right answer"),
    ("the accuracy falls from 0.996 to 0.701, and from 0.961 to 0.781", "s08_measure",
     "trained without space              0.996               0.701"),
    ("the accuracy falls from 0.996 to 0.701, and from 0.961 to 0.781", "s08_measure",
     "trained with space                 0.781               0.961"),
    ("the accuracy falls from 0.996 to 0.848, and the sums suffer most, 0.759 against 0.992",
     "s09_double_begin", "  2                0.848    0.937   0.759     0.998"),
    ("Dropping the token costs less here, 0.916", "s09_double_begin", "  0                0.916"),
    ("\\emph{green} for 0.852 of the dialogues and the sum for none", "s10_injection",
     "naive encode    answers the real request 0.000, the injected one 0.852"),
    ("The model still answers the colour for 0.412 of these requests and the sum for none",
     "s10_injection", "chat tokeniser  answers the real request 0.000, the injected one 0.412"),
    ("breaks the property on 8\\,494 of the strings, the shortest a bare \\texttt{<|end|>}", "s11_fix",
     "naive encode    10,000 strings, 8494 break the property, the shortest '<|end|>'"),
    ("the chat tokeniser on none", "s11_fix", "chat tokeniser  10,000 strings, 0 break the property"),
    ("the space changes the first text piece, at 2", "s12_golden", "space before text  fails at position 2"),
    ("the second beginning shifts everything from 1", "s12_golden", "two <|begin|>      fails at position 1"),
    ("the missing end token first differs at 11", "s12_golden", "no <|end|>         fails at position 11"),
    ("the naive encoder at 29", "s12_golden", "naive encode       fails at position 29"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    bugs = {r["name"]: r["accuracy"] for r in csv.DictReader(open(FIG / "bugs.csv"))}
    assert bugs == {"none": "0.996", "space at serving": "0.701", "space in training": "0.781",
                    "two begins": "0.848", "no begin": "0.916", "no end": "0.000",
                    "injection": "0.000"}
    strip = list(csv.DictReader(open(FIG / "strip.csv"), delimiter=";"))
    assert len(strip) == 24 and sum(r["role"] == "special" for r in strip) == 7


def test_derived_numbers():
    assert round(0.996 - 0.701, 3) == 0.295 and round(0.961 - 0.781, 2) == 0.18
    assert round(0.996 - 0.848, 3) == 0.148 and round(0.996 - 0.916, 3) == 0.080
    assert round(512 * 0.996) == 510
    for phrase in ("The other direction costs 0.18", "the model gets 510 of the 512 right",
                   "Two beginnings cost 0.148 of accuracy", "none costs 0.080",
                   "three in ten wrong"):
        assert phrase in TEX, phrase
