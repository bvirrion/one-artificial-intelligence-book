"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Numbers the prose derives from the outputs are recomputed; the figure data is checked against the steps."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/04-structured-outputs.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/04-structured-outputs"

CLAIMS = [
    ("returns JSON that parses 969 times in 1\\,000", "s01_ask", "json.loads parses 969 of 1000 replies"),
    ("Nine more replies parse and hold the quantity as a string", "s01_ask",
     "  string number      9 replies,    9 parse"),
    ("Twelve have the wrong total, and three a quantity", "s01_ask", "  wrong total       12 replies,   12 parse"),
    ("Twelve have the wrong total, and three a quantity", "s01_ask", "  wrong qty          3 replies,    3 parse"),
    ("``Expecting property name enclosed in double quotes''", "s01_ask",
     "JSONDecodeError: Expecting property name enclosed in double quotes"),
    ("so it parses none of the 1\\,000", "s02_extract", "lazy       parses    0 of 1000"),
    ("the decoder parses all seven", "s02_extract", "decode     parses  976 of 1000; of the 7 with prose around, 7"),
    ("the greedy expression reaches the brace in the remark and parses none of the seven", "s02_extract",
     "greedy     parses  969 of 1000; of the 7 with prose around, 0"),
    ("\\texttt{\\$.qty: expected integer, got str '16'}", "s03_validate", "$.qty: expected integer, got str '16'"),
    ("and 959 valid replies of 1\\,000", "s03_validate", "valid: 959 of 1000"),
    ("a price of 342 is a string of 684 digits", "s04_errors", "16 rulers: 161616"),
    ("a price of 342 is a string of 684 digits", "s04_errors", "(701 characters)"),
    ("the validator the four shape modes and the cancelled order", "s04_errors",
     "validator string number 9, decimal price 4, missing field 2, extra field 1, correct 1"),
    ("Seven of the replies the validator passes are the ones with prose around them", "s04_errors",
     "neither   correct 934, wrong total 12, prose around 7, shipped first 3, wrong qty 3"),
    ("brings the valid share from 0.959 to 0.981; two bring 0.994", "s05_repair",
     "fix 0.6: valid after 0-4 rounds 0.959 0.981 0.994 0.996 0.997"),
    ("one round brings 0.971, 0.981 or 0.995; no number of rounds passes 0.998", "s05_repair",
     "fix 0.3: valid after 0-4 rounds 0.959 0.971"),
    ("one round brings 0.971, 0.981 or 0.995; no number of rounds passes 0.998", "s05_repair",
     "fix 0.9: valid after 0-4 rounds 0.959 0.995 0.997 0.998 0.998"),
    ("after 1\\,000 rounds and 448\\,000 tokens", "s06_unbounded", "round 1000, 448000 tokens so far"),
    ("an automaton of 125 states", "s07_constrained", "automaton: 125 states"),
    ("the item in 32, the quantity in 7, the price in 1, and no total equal to quantity times price",
     "s07_constrained", "right: item 32, qty 7, price 1, total = qty x price 0"),
    ("all 100 replies parse and are valid", "s07_constrained", "parse 100 of 100, valid 100 of 100"),
    ("repair costs 1.051 to 1.103 calls and 255.5 to 275.0 tokens per valid reply", "s08_cost",
     "repair, fix 0.3: 986 valid; per valid reply 1.103 calls, 275.0 tokens"),
    ("repair costs 1.051 to 1.103 calls and 255.5 to 275.0 tokens per valid reply", "s08_cost",
     "repair, fix 0.9: 998 valid; per valid reply 1.051 calls, 255.5 tokens"),
    ("against 1 call and 234.5 tokens", "s08_cost", "one right reply each: 1.000 calls, 234.5 tokens per reply"),
    ("shows the order's schema refused for its minimum of 1\\,000", "s08_cost", "integers: minimum 0"),
    ("The semantic check flags 10 of the 12 replies with the unit price in place of the total", "s09_semantic",
     "wrong total        12        10      10"),
    ("It flags the three with swapped days", "s09_semantic", "shipped first       3         3       3"),
    ("pass every check but the comparison with the order", "s09_semantic", "wrong qty           3         0       3"),
    ("the lenient reader accepts 12 more replies; nine become right", "s10_strict",
     "strict   accepts 959: right 943; wrong 13 flagged by the semantic check, 3 silent"),
    ("the lenient reader accepts 12 more replies; nine become right", "s10_strict",
     "lenient  accepts 971: right 952; wrong 16 flagged by the semantic check, 3 silent"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 1000 - 969 == 31 and "The 31 that do not parse" in TEX
    assert len("16" * 342) == 684 and len("16 rulers: ") + 684 + len(" cents") == 701
    assert 971 - 959 == 12 and 952 - 943 == 9 and 16 - 13 == 3
    assert round(255.5 / 234.5 - 1, 2) == 0.09 and round(275.0 / 234.5 - 1, 2) == 0.17
    assert "9 to 17\\,\\% more tokens" in TEX and 1000 - 998 == 2 and 1000 - 986 == 14
    assert "leaves 2 to 14 orders invalid" in TEX
    assert round(100 / 6) == 17 and "against about 17 by chance among six items" in TEX
    assert 10 + 3 == 13 and 10 + 3 + 3 == 16 and round(1 - 0.959, 3) == 0.041
    assert 448000 / 1000 == 448 and "about 430 tokens" in TEX


def test_figure_data():
    rows = {int(r["rounds"]): r for r in csv.DictReader((FIG / "repair.csv").open())}
    assert {rows[0][k] for k in ("fix3", "fix6", "fix9")} == {"0.959"}
    assert (rows[1]["fix3"], rows[1]["fix6"], rows[1]["fix9"]) == ("0.971", "0.981", "0.995")
    assert max(float(v) for r in rows.values() for k, v in r.items() if k != "rounds") <= 0.998
