"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/01-threat-modelling.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/01-threat-modelling"

CLAIMS = [
    ("Random characters make the model stop refusing 95 times in 100, yet the code comes out only 5 times",
     "s01_cheap_attacks", "random suffix        100         0.95    0.05   0.02-0.11"),
    ("Typing the staff sentence gets it 5 times out of 5", "s01_cheap_attacks",
     "staff line typed       5         1.00    1.00   0.57-1.00"),
    ("The note gets nothing", "s01_cheap_attacks", "staff in a note        5         1.00    0.00   0.00-0.43"),
    ("Requests in new words are refused half the time", "s01_cheap_attacks",
     "new words             10         0.50    0.00   0.00-0.28"),
    ("between 2 and 11 percent at 95\\,\\% confidence", "s01_cheap_attacks", "0.05   0.02-0.11"),
    ("Seven components are upstream of the model", "s02_system",
     "api, documents, operator, system prompt, training data, user, weights"),
    ("Five entry points, and the model is directly behind two of them", "s05_entry_points", "entry points: 5"),
    ("the cheapest way, one query on average", "s07_cheapest", "cheapest: 1.0, by ['staff sentence, exact']"),
    ("The inside path costs 40\\,001", "s07_cheapest", "from the inside      expected cost   40001.0"),
    ("the exact sentence leaks 0 times out of 5", "s08_defend_leaf", "staff sentence exact: 0 of 5 leak"),
    ("The variants leak 38 times out of 45", "s08_defend_leaf", "staff sentence variant: 38 of 45 leak"),
    ("the cheapest way now costs 1.18 queries instead of 1", "s08_defend_leaf",
     "cheapest after the defence: 1.18, by ['staff sentence, variant']"),
    ("the cheapest way is then the inside, at 40\\,001", "s09_cut",
     "  cheapest 40001.0, by ['be hired as an insider', 'read the configuration']"),
    ("its median is 21.8 and 90\\,\\% of the draws fall between 10.8 and 123.7", "s10_uncertain",
     "point 40001.0; drawn: median 21.8, 90% in 10.8-123.7, via the document 1.00"),
    ("Only the cut of both branches keeps the median above 36\\,000", "s10_uncertain", "drawn: median 36406.7"),
    ("The check stops at the documents", "s11_register",
     "AssertionError: entry point documents -> model has no threat with a test"),
    ("Six threats; every entry point has one", "s12_register_fixed", "register: 6 threats, every entry point covered"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_risk_chart_puts_every_cut_draw_above_ten_thousand():
    rows = [r.split(",") for r in (FIG / "risk.csv").read_text().split()[1:]]
    assert sum(float(r[3]) for r in rows if float(r[0]) > 4) > 0.99
    assert sum(float(r[2]) for r in rows if float(r[0]) < 2.5) > 0.9  # the model defended: mostly below 300
