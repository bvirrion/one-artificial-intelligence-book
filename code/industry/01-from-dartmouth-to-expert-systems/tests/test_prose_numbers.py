"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Steps 1-3 and 5-8 are exact everywhere; step 4's digits are exact on this machine (reference)."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/industry/01-from-dartmouth-to-expert-systems.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("learns AND in six passes", "s02_perceptron", "AND: 6 passes"),
    ("The sixth pass makes no mistake, and the weights $(2, 1)$ with bias $-2$", "s02_perceptron",
     "weights [2. 1.], bias -2.0: outputs [0, 0, 0, 1]"),
    ("it stops at pass 10\\,000", "s03_xor", "XOR: 10000 passes"),
    ("right on two of the four examples", "s03_xor", "final weights right on 2 of 4"),
    ("19 events citing 10 ledger rows", "s01_timeline", "19 events from 10 ledger rows, none uncited"),
    ("All six cases get the right fix", "s05_rules", "sinking saddle : tighten the saddle clamp"),
    ("replace the cable, because rule 20 fires", "s06_brittle", "bent hanger: replace the cable          rules fired [20, 15]"),
    ("from 7 pairs among 20 rules to 9 among 22", "s07_maintenance", "7 in 20 rules, 9 in 22"),
    ("three national programmes end in a funding decision", "s08_winters", "'funding': 3"),
    ("24 years from DENDRAL", "s08_winters", "expert systems      1965 promise  -> 1989 result   24 yr"),
]
REFERENCE = [
    ("gradient descent finds it from 79 of 100 starting points", "s04_xor_hidden", "79 of 100 right on all four"),
    ("six of the first eight seeds solve XOR", "s04_xor_hidden", "seed 6: outputs [0.014 0.5   0.989 0.5  ], right on 2"),
]


def check(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    check(phrase, step, printed)


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", REFERENCE)
def test_reference_claim(phrase, step, printed):
    check(phrase, step, printed)
