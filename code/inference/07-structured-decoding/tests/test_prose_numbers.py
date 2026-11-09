"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/07-structured-decoding.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/07-structured-decoding"

CLAIMS = [
    ("The mask did its job: four digits, four times.", "s01_mask", "'My favourite colour is '                               -> 2000"),
    ("puts \\texttt{2000} first after any prompt", "s01_mask",
     "'The boiling point of water, in degrees Celsius, is '   -> 2000"),
    ("The compiled automaton has five states", "s03_compile", "5 states; accepting: [2, 3, 4]"),
    ("Four tokens of 512 can follow the quote: three letters and the merge \\texttt{ph}", "s04_tokens",
     "tokens that fit after the quote: 4 of 512: 'b', 'm', 'p', 'ph'"),
    ("among them \\texttt{pe}, \\texttt{per}, \\texttt{pl} and \\texttt{ment}", "s04_tokens",
     "tokens whose first character fits: 8; some that then fail: 'pe', 'per', 'pl', 'ment'"),
    ("takes seven tokens", "s04_tokens", "['\"', 'ph', 'y', 's', 'ic', 's', '\"']"),
    ("\\texttt{json.loads} rejects all 100", "s05_first_char", "parse as JSON: 0/100; match the schema's pattern: 0/100"),
    ("All 100 samples parse and match.", "s06_online", "parse as JSON: 100/100; match the schema's pattern: 100/100"),
    ("of the $75 \\times 528 = 39\\,600$ entries of the chapter's schema, 3,832 are allowed", "s07_index",
     "       12      75          3,832"),
    ("an automaton of 75 states", "s08_schema", "75 states, 3,832 allowed (state, token) pairs, at least 33 tokens"),
    ("\\texttt{up\\_to(120)} writes the exact set as four alternatives", "s08_schema",
     "(0|[1-9][0-9]{0,1}|1[0-1][0-9]|120)"),
    ("Without the constraint, 8 samples in 100 begin with some JSON value and none with an object", "s09_valid",
     "unconstrained: 8/100 start with a JSON value, 0/100 with an object"),
    ("with it, all 100 are records", "s09_valid", "constrained  : 100/100 start with a JSON value, 100/100 with an object"),
    ("in two runs of three it writes until its block of 128 tokens is full", "s10_no_end",
     "seed 1: ValueError: 128 cached + 1 new tokens > block size 128"),
    ("52 samples in 100 do not parse", "s10_no_end", "with a limit of 40 tokens and no budget: 48/100 finished"),
    ("At a limit of 40, 47 notes closed on the model's own choice", "s11_budget",
     "limit 40: 100/100 parse, 47 closed before the limit"),
    ("At the shortest limit, 11 tokens, the mask allows nothing but the empty note", "s11_budget",
     "limit 11: 100/100 parse, 0 closed before the limit; '{\"note\": \"\"}'"),
    ("The shortest record takes 33 tokens", "s12_too_short", "the shortest finished text takes 33 tokens"),
    ("twenty give a crash in the sampler", "s12_too_short", "20 tokens: RuntimeError: probability tensor contains"),
    ("the stack reaches depth 5, and every list parses", "s13_nesting", "depth 5, json.loads: list"),
    ("The expression accepts depth 2 and rejects depth 3", "s13_nesting", "[[[1]]]        regex for depth 2: rejected"),
    ("the model gave that token 18\\,\\% of its probability on average, and at 722 of the 2,938 steps under 1\\,\\%",
     "s14_distortion", "fixed text   2938               0.823   0.935                                722"),
    ("In the field and the age the mask removed 85 to 92\\,\\% on average", "s14_distortion",
     "age           289               0.915"),
    ("In the field and the age the mask removed 85 to 92\\,\\% on average", "s14_distortion",
     "field         542               0.848"),
    ("In the name it removed a median of 0.4\\,\\%", "s14_distortion", "name          849               0.150   0.004"),
    ("63 to 66 in 100 samples for biology whoever the scientist is", "s15_false",
     "Charles Darwin        biology  math 33, physics 1, biology 66           66/100"),
    ("Newton is wrong 99 times in 100", "s15_false",
     "Isaac Newton          biology  math 35, physics 1, biology 64           1/100"),
    ("63 to 66 in 100 samples for biology whoever the scientist is", "s15_false",
     "Carl Friedrich Gauss  biology  math 36, physics 1, biology 63           36/100"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert 75 * 528 == 39_600 and round(1 - 0.823, 2) == 0.18 and 100 - 48 == 52
    assert "a schema check passes all 300" in TEX
    assert "\\texttt{0}, \\texttt{12}, \\texttt{-0}" in TEX  # the figure's allowed tokens, checked in exercise 1


def test_figure_data():
    rows = [line.split(",") for line in (FIG / "valid.csv").read_text().split()[1:]]
    assert [r[0] for r in rows][0] == "33" and all(r[1] == "0" and r[3] == "100" for r in rows)
    mask = [int(r[2]) for r in rows]
    assert mask[0] == 0 and mask[-1] == 100 and mask == sorted(mask)


def test_measured_structure():
    """The measured steps: counts and shapes, never the times."""
    online = (OUT / "s06_online.txt").read_text(encoding="utf8")
    assert "4618 steps" in online
    mask, model = map(float, re.search(r"mask (\d\.\d+) ms, model (\d\.\d+) ms", online).groups())
    assert mask < model
    index = (OUT / "s07_index.txt").read_text(encoding="utf8").splitlines()[2:]
    assert [line.split()[:3] for line in index] == [["12", "75", "3,832"], ["48", "111", "16,396"],
                                                     ["192", "255", "66,652"]]
    assert all(float(line.split()[4]) > 10 * float(line.split()[5]) for line in index)
    speed = (OUT / "s16_speed.txt").read_text(encoding="utf8")
    assert "10 answers, 473 tokens" in speed
    ratios = [float(x) for x in re.findall(r"(\d\.\d\d) times unconstrained", speed)]
    assert ratios[0] == 1.0 and ratios[1] < ratios[2]
    cost = [line.split(",") for line in (FIG / "measured_cost.csv").read_text().split()[1:]]
    assert [r[1] for r in cost] == ["75", "87", "111", "159", "255", "447"]
    assert all(float(r[4]) > 10 * float(r[5]) for r in cost)
