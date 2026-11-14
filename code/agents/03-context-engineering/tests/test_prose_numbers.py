"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Numbers the prose derives from the outputs are recomputed; the figure data is checked against the steps."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/03-context-engineering.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/03-context-engineering"

CLAIMS = [
    ("The first turn costs 723 tokens and the history 62 of them", "s01_sections",
     "   1         85       287        75       212        62      723"),
    ("By turn 25 the history is 7\\,365 tokens and the request 8\\,025", "s01_sections",
     "  25         85       287        75       211      7365     8025"),
    ("by turn 40 it would be 12\\,320", "s01_sections", "  40         85       287        75       210     11661    12320"),
    ("refuses turn 25's, 8\\,025 tokens against 7\\,936", "s02_overflow",
     "400 prompt is 8025 tokens; 8192 minus max_tokens 256 leaves 7936"),
    ("at turn 40 the history starts at turn 14 and holds five of the eight facts", "s03_truncate",
     "turn 40: 7907 tokens, oldest turn 14; rule GONE; facts 5 of 8"),
    ("from turn 25 every request fits and none holds the rule", "s03_truncate",
     "turn 25: 7924 tokens, oldest turn 1; rule GONE"),
    ("at turn 32 the agent opens the draft", "s03_truncate", "turn 32: result 31 offers"),
    ("by turn 40 the builder has dropped 14 calls and 14 results, and four of the eight facts are left",
     "s04_pinned", "turn 40: 7556 tokens; dropped {'call': 14, 'result': 14}; rule kept; facts 4 of 8"),
    ("with the passages before the history, 7.7\\,\\% of the tokens sent", "s05_order",
     "retrieved, then history: sent 230830, cached  7.7%, billed 214875; from turn 25  5.9%"),
    ("the bill falls from 214\\,875 to 107\\,336 token prices", "s05_order",
     "history, then retrieved: sent 230830, cached 59.4%, billed 107336; from turn 25 34.5%"),
    ("to 5.9\\,\\% and 34.5\\,\\%", "s05_order", "from turn 25 34.5%"),
    ("4\\,810 tokens at turn 40 instead of 7\\,556", "s06_clear",
     "turn 40: pinned  7556 tokens, facts 4; cleared  4810 tokens, facts 2; stated 8"),
    ("the session compacts at turns 20 and 35", "s07_compact", "compacted at turns [20, 35]"),
    ("the rule is lost 27 times", "s07_compact", "the agent opens the draft 27 times"),
    ("at turn 32 the agent opens one", "s07_compact", "  turn 32: the agent opens the draft"),
    ("at turn 40, compaction holds 0.80 of the facts, pinning 0.71, truncation 0.61 and clearing 0.23",
     "s08_survival", "compact    1.00  0.96  0.90  0.92  0.87  0.80"),
    ("at turn 40, compaction holds 0.80 of the facts, pinning 0.71, truncation 0.61 and clearing 0.23",
     "s08_survival", "clear      0.78  0.48  0.43  0.33  0.27  0.23"),
    ("at turn 40, compaction holds 0.80 of the facts, pinning 0.71, truncation 0.61 and clearing 0.23",
     "s08_survival", "truncate   1.00  1.00  0.97  0.79  0.70  0.61"),
    ("at turn 40, compaction holds 0.80 of the facts, pinning 0.71, truncation 0.61 and clearing 0.23",
     "s08_survival", "pinned     1.00  1.00  0.99  0.89  0.82  0.71"),
    ("ASSISTANT still follows it in 138 of 300", "s09_assistant", "rule cut 300, follows it 138"),
    ("Pinned, the rule is followed 299 times", "s09_assistant", "rule in the request 300, follows it 299"),
    ("truncation gets none right and pinning two", "s10_answerable",
     "truncate             0 / 50        22 / 50     10699030            -"),
    ("truncation gets none right and pinning two", "s10_answerable",
     "pinned               2 / 50        50 / 50     10662492      5331246"),
    ("Compaction sends 7.48 million tokens over the 50 sessions against pinning's 10.66 million", "s10_answerable",
     "compact 0.8          9 / 50        50 / 50      7476737       830749"),
    ("9 reports right at 0.8, 26 at 0.95, all 50 at 1.0, where each right report costs 149\\,651 tokens",
     "s10_answerable", "compact 0.95        26 / 50        50 / 50      7477465       287595"),
    ("9 reports right at 0.8, 26 at 0.95, all 50 at 1.0, where each right report costs 149\\,651 tokens",
     "s10_answerable", "compact 1.0         50 / 50        50 / 50      7482571       149651"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 85 + 287 + 75 == 447 and "the fixed sections stay at 447 tokens" in TEX
    assert round((12320 - 62 - 85 - 287 - 75 - 210) / 12320 * 100) == 94 and "94\\,\\% of it would be tool" in TEX
    assert 8192 - 256 == 7936 and 85 + 287 + 75 + 212 + 62 == 721  # framing tokens make it 723
    assert 50 - 22 == 28 and "opens the draft in 28 of the 50 sessions" in TEX
    assert round(1 - 7476737 / 10662492, 2) == 0.30 and "for 30\\,\\% fewer tokens than pinning" in TEX
    assert round((100 * 0.2 * 0.8) ** 0.5) == 4 and "has a standard deviation of 4" in TEX
    assert "23 / 50" not in TEX


def test_figure_data():
    surv = {int(r["turn"]): r for r in csv.DictReader((FIG / "survival.csv").open())}
    for col, want in (("truncate", "0.61"), ("pinned", "0.71"), ("clear", "0.23"), ("compact", "0.80")):
        assert f"{float(surv[40][col]):.2f}" == want
    assert float(surv[7]["clear"]) == 1.0 and float(surv[8]["clear"]) < 1.0  # clearing loses facts from turn 8
    assert float(surv[23]["truncate"]) == 1.0 and float(surv[24]["truncate"]) < 1.0
    assert float(surv[17]["compact"]) == 1.0 and float(surv[18]["compact"]) < 1.0
    assert f"{float(surv[25]['compact']):.2f}" == "0.90"
    rows = {int(r["turn"]): {k: int(v) for k, v in r.items()} for r in csv.DictReader((FIG / "sections.csv").open())}
    assert sum(v for k, v in rows[25].items() if k.startswith("t") and k != "turn") <= 7936
    for turn in (20, 35):
        size = sum(v for k, v in rows[turn].items() if k.startswith("c"))
        assert 2200 < size < 2400  # "about 2,300 tokens at turns 20 and 35"
    assert {rows[t]["csummary"] for t in range(20, 41)} <= {133, 166} and rows[19]["csummary"] == 0
