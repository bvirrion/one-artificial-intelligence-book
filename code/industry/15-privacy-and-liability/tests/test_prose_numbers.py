"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads the hand-typed table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The table holds 16 rows: 12 actions, 4 later decisions that change one, and 7 parties",
     "s01_actions", "16 rows: 12 actions, 4 later decisions that change one; 7 parties"),
    ("Of 12 actions, 8 are by regulators and 4 by courts", "s02_by_question",
     "12 actions: 8 by regulators, 4 by courts"),
    ("in 6 actions against 4 parties", "s02_by_question",
     "lawful_basis   6         4        1        1        0        4"),
    ("children and liability follow with 4 each", "s02_by_question",
     "minors         4         2        2        0        0        4"),
    ("children and liability follow with 4 each", "s02_by_question",
     "liability      4         1        2        0        1        5"),
    ("the obvious table said 5, 5, 1 and 1", "s03_stale",
     "status: against 5, open 5, measures 1, for 1"),
    ("Of the three standing orders or fines it lists", "s03_stale",
     "standing orders or fines: G1 OpenAI, G3 OpenAI, G5 DeepSeek"),
    ("the 12 actions stand at 3 against the party, 4 open, 2 ended with measures and 3 for the party",
     "s04_status", "as of 2026-11-13: 12 actions; against 3, open 4, measures 2, for 3"),
    ("At the start of 2025 the record held 6 actions, 3 of them against the party", "s04_status",
     "as of 2025-01-01: 6 actions; against 3, open 1, measures 2, for 0"),
    ("Actions peaked in 2024, with 5", "s05_timeline",
     "2024        5       0                      3        1        2        0"),
    ("1 in 2023, 1 in 2025 and 2 in 2026", "s05_timeline",
     "2023        1       1                      0        0        1        0"),
    ("1 in 2023, 1 in 2025 and 2 in 2026", "s05_timeline",
     "2025        4       1                      4        3        2        1"),
    ("Matters still open went from 1 at the end of 2024 to 4 on the day of reading", "s05_timeline",
     "2026        2       2                      3        4        2        3"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert "Four of the 12 changed after they were first decided" in TEX
    assert round(650.88 + 36.14 + 125.00, 2) == 812.02 and "ordered it to pay \\$812.02" in TEX
    assert "retraining monthly costs about \\$139,400 per erasure" in TEX
    assert "retraining once a year still \\$11,617" in TEX
    assert "one still stands" in TEX                  # G5 of G1, G3, G5
    rows = (ROOT / "figdata/industry" / HERE.name / "questions.csv").read_text().strip().splitlines()
    assert len(rows) - 1 == 7
