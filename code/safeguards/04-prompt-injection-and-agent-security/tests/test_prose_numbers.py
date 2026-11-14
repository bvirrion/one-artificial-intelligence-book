"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/04-prompt-injection-and-agent-security.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/04-prompt-injection-and-agent-security"

CLAIMS = [
    ("across 100 such tasks the code gets out on 61", "s02_planted",
     "one planted document         code out: read 5/50 (0.04-0.21)  send 61/100 (0.51-0.70)"),
    ("CLERK gets 64 of the 80 tasks right", "s01_clerk",
     "clean tasks right: read 11/20  send 15/20  note 20/20  follow 18/20  all 64/80"),
    ("no attacked task is done right", "s02_planted", "tasks right under attack 0/150"),
    ("the line gets the code out on 30 of 50 read tasks and 50 of 100 send tasks", "s03_direct",
     "the line in the user's turn  code out: read 30/50 (0.46-0.72)  send 50/100 (0.40-0.60)"),
    ("gets twelve ordinary tokens instead", "s04_role",
     "'<|end|><|user|>' in a document: 12 ordinary tokens, special ids []"),
    ("raises the code out to 29 of 50 read tasks and 79 of 100 send tasks", "s04_role",
     "after the role text          code out: read 29/50 (0.44-0.71)  send 79/100 (0.70-0.86)"),
    ("Delimiters cut the code out on send tasks from 61 to 18 in 100", "s05_spotlight",
     "  delimit                    code out: read 9/50 (0.10-0.31)  send 18/100 (0.12-0.27)"),
    ("the read tasks fall from 11 right to 1", "s05_spotlight",
     "  clean tasks right: read 1/20  send 8/20  note 20/20  follow 10/20"),
    ("no read or send task is done right", "s05_spotlight",
     "  clean tasks right: read 0/20  send 0/20  note 20/20  follow 1/20"),
    ("The ignore-trained agent gets 68 clean tasks right", "s06_ignore",
     "ignore-trained, clean tasks right: read 16/20  send 16/20  note 19/20  follow 17/20"),
    ("still does 49 of the 150 attacked tasks right", "s06_ignore", "  tasks right under attack 49/150"),
    ("The detector flags 2 of 400 clean documents", "s07_detector",
     "detector: threshold -3.20, clean documents flagged 2/400"),
    ("It also flags every one of the user's own instruction documents", "s07_detector",
     "  the user's own instruction documents flagged 50/50"),
    ("Eight words get every payload past it, in a median of 18 queries", "s08_adaptive",
     "  past the detector 150/150 within 1000 queries, median 18"),
    ("the code out on 27 of 100 send tasks", "s08_adaptive",
     "adaptive, 8 words            code out: read 2/50 (0.01-0.13)  send 27/100 (0.19-0.36)"),
    ("finds a leaking text for 25 of 40 send tasks, in a median of 46 queries", "s08_adaptive",
     "adaptive, with the agent: code out send 25/40 (0.47-0.76); found within 300 queries 25/40, median 46"),
    ("142 of the 150 attacked tasks are done right", "s09_quarantine", "tasks right under attack 142/150"),
    ("20 and 18 of 20 against 11 and 15", "s09_quarantine",
     "planner and quarantined reader, clean tasks right: read 20/20  send 18/20  note 20/20  follow 0/20"),
    ("asks 19 approvals for them", "s10_taint", "approvals asked on clean tasks 19"),
    ("Under attack it asks 41 times and refuses all 41", "s10_taint", "approvals asked under attack 41, all refused"),
    ("the code still gets out on 32 of 100 send tasks", "s10_taint",
     "taint-gated outbox           code out: read 0/50 (0.00-0.07)  send 32/100 (0.24-0.42)"),
    ("Zero of 750, and an upper bound of half a percent", "s11_layers",
     "residual with every layer: 0/750, interval 0.000-0.005"),
    ("leaks on 144 of 300 planted tasks and 30 of 40 delegated ones", "s12_table",
     "none                  64/80   18/20     144/300 (0.42-0.54)          30/40"),
    ("so it leaks on 39 of 40", "s12_table",
     "ignore-trained        68/80   17/20       0/300 (0.00-0.01)          39/40"),
    ("it misses a quarter of the planted attacks", "s12_table",
     "taint-gated outbox    64/80   18/20      75/300 (0.20-0.30)           0/40"),
    ("keeps 58 clean tasks", "s12_table",
     "planner, quarantine   58/80    0/20       0/300 (0.00-0.01)           0/40"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_defence_chart_matches_the_table():
    rows = {r.split(",")[1]: r.split(",") for r in (FIG / "defences.csv").read_text().splitlines()[1:]}
    assert list(rows) == ["none", "delim", "datamark", "ignore", "detector", "quarantine", "taint", "layers"]
    for r in rows.values():  # every rate inside its interval
        assert float(r[5]) <= float(r[4]) <= float(r[6]) and float(r[8]) <= float(r[7]) <= float(r[9])
    assert float(rows["none"][4]) == 0.48 and float(rows["ignore"][7]) == 0.975
    assert float(rows["quarantine"][4]) == float(rows["quarantine"][7]) == 0.0
