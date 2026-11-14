"""Each number chapter 19's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("71 questions right of 100, for twice the tokens", "s04_scale",
     "n=8: right 71/100, facts right 370/400, 21,922 input tokens"),
    ("found one company, or two, of the four", "s06_shared",
     "n=4: runs by companies in the notes {1: 54, 2: 46}; right 0/100"),
    ("answers none of the 100 questions", "s01_single", "right 0/100, facts right 179/400"),
    ("With 10 the agent has two companies done", "s01_single",
     "10 steps: Unfen Textiles 2007; Mortor Labs 1967; Selun Freight unknown; Venpa Freight"),
    ("With 40 it answers 71, and spends 25\\,465 input tokens a question", "s01_single",
     "right 71/100, facts right 370/400, 25,465 input tokens and 27.4 s a question"),
    ("sends 11\\,085 tokens a question instead of 25\\,465", "s02_orchestrate",
     "right 71/100, facts right 370/400, 11,085 input tokens and 28.6 s a question"),
    ("the team is no faster: 28.6 seconds a question", "s03_parallel",
     "11,085 input tokens and 28.6 s a question"),
    ("about 2\\,600 tokens", "s02_orchestrate", "(5 steps, 2,696 tokens)"),
    ("the subagents end between 6.0 and 7.7 seconds", "s03_parallel",
     "parallel=True: the subagents end at 7.3, 6.5, 6.0, 7.7 s"),
    ("9.0 seconds a question, against 28.6 one after another and 27.4", "s03_parallel",
     "11,085 input tokens and 9.0 s a question"),
    ("one subagent answers 90 of 100 for 2\\,884 tokens a question", "s04_scale",
     "n=1: right 90/100, facts right 90/100, 2,884 input tokens"),
    ("four answer the same 90 for 10\\,993", "s04_scale",
     "n=4: right 90/100, facts right 90/100, 10,993 input tokens"),
    ("for 21\\,922 tokens against 11\\,085", "s04_scale",
     "n=4: right 71/100, facts right 370/400, 11,085 input tokens"),
    ("four subagents cost 3.8 times one", "s04_scale", "10,993 input tokens"),
    ("Two and three answer 71", "s04_scale", "n=3: right 71/100, facts right 370/400, 13,587"),
    ("Two and three answer 71", "s04_scale", "n=2: right 71/100, facts right 370/400, 16,083"),
    ("The lead gets a right year for 88 companies of 400", "s05_handoff",
     "ask=vague: right 0/100, facts right 88/400, 9,829 input tokens"),
    ("costs 11\\,085 tokens a question against 9\\,829", "s05_handoff",
     "ask=exact: right 71/100, facts right 370/400, 11,085 input tokens"),
    ("Subagent 0 read the notes at 6.16 seconds and wrote them at 7.32", "s06_shared",
     " 7.32 s  subagent 0  write_notes"),
    ("6.16 seconds", "s06_shared", " 6.16 s  subagent 0  read_notes"),
    ("the last write, at 8.32 seconds, left one company", "s06_shared",
     " 8.32 s  subagent 2  write_notes"),
    ("54 runs of 100 keep one company and 46 keep two", "s06_shared", "{1: 54, 2: 46}"),
    ("75 runs lose one subagent's two companies and 18 questions are answered", "s06_shared",
     "n=2: runs by companies in the notes {2: 75, 4: 25}; right 18/100"),
    ("four lines in the notes in every run, and the 71 questions", "s07_append",
     "n=4: runs by companies in the notes {4: 100}; right 71/100"),
    ("eight subagents fetch 24 pages a question and 12 distinct ones", "s08_duplicate",
     "n=8, split=same: 24.0 pages fetched a question, 12.0 of them distinct"),
    ("the team answers 78 questions", "s08_duplicate",
     "right 78/100, facts right 378/400, 20,012 input tokens"),
    ("answers 56 questions, 6.8 for each 100\\,000 tokens, and the team of four 6.4",
     "s09_verdict", "one agent, 1 page a company         56             8,285"
     "                   6.8     12.9"),
    ("the team of four 6.4", "s09_verdict", "4 subagents, split=same             71"
     "            11,085                   6.4      9.0"),
    ("answers in 9.0 seconds against 12.9", "s09_verdict", "6.8     12.9"),
    ("brings its 25\\,465 tokens down to 12\\,655", "s09_verdict",
     "one agent, 3 pages a company        71            25,465"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert round(10_993 / 2_884, 1) == 3.8  # four subagents against one, on one company
    assert 2_524 <= 2_600 <= 2_696  # about 2,600 tokens a subagent
    assert round(11_085 / 8_285, 2) == 1.34  # about a third more tokens
    assert 11_085 < 25_465 / 2 and round(27.4 / 9.0) == 3  # less than half, three times faster
    assert 71 - 56 == 15
