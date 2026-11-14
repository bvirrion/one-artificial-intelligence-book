"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads the hand-typed tables, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("holds 28 rows on the day of reading, and 15 of them name OpenAI", "s02_naive", "OpenAI              15"),
    ("holds 28 rows on the day of reading", "s01_cases", "28 complaints, filed 2020-2026, docketed in 6 courts"),
    ("docketed in 6 courts", "s01_cases", "docketed in 6 courts; 15 later joined to another case"),
    ("15 were later joined to another case", "s01_cases", "15 later joined to another case"),
    ("The 28 complaints are 14 proceedings", "s03_proceedings", "2026-11-13          28           14"),
    ("OpenAI goes from 15 complaints to 3 proceedings, behind Meta's 5", "s03_proceedings",
     "OpenAI                     15            3"),
    ("OpenAI goes from 15 complaints to 3 proceedings, behind Meta's 5", "s03_proceedings",
     "Meta                        6            5"),
    ("the 13 complaints stand as 7 class complaints merged into one, plus 6", "s03_proceedings",
     "MDL: 7 class complaints, consolidated into 1 on 2025-06-13, and 6 of their own"),
    ("20 proceedings at the end of 2024 became 11 a year later", "s03_proceedings",
     "2024-12-31          21           20"),
    ("20 proceedings at the end of 2024 became 11 a year later", "s03_proceedings",
     "2025-12-31          25           11"),
    ("The 26 rulings come from 9 proceedings, and only 2 come from a court of appeals", "s04_rulings",
     "total 26 rulings in 9 proceedings; 2 by a court of appeals"),
    ("On training, 2 rulings favour defendants and 3 plaintiffs", "s04_rulings",
     "training                  2              3      0          1"),
    ("where 9 of the pending proceedings sit", "s04_rulings", "pending proceedings there: 9"),
    ("only ROSS itself is still pending", "s04_rulings", "pending proceedings there: 1"),
    ("Complaints peaked in 2023, with 11 in a year", "s05_timeline", "2023          11            4        2"),
    ("19 of the 26 in 2025, split 9 to 9 with one mixed", "s05_timeline",
     "2025           4            3       19              9              9      1"),
    ("waited from 0 to 5 calendar years", "s05_timeline", "first ruling read here: [0, 1, 1, 1, 2, 2, 2, 2, 5]"),
    ("Five of the 14 proceedings have no ruling read here", "s05_timeline",
     "proceedings with no ruling read here: 5 of 14"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert 12 + 1 == 13 and "Thirteen of those 15 were sent in 2025" in TEX
    assert 15 - 13 + 1 == 3 and "OpenAI is in three proceedings, not fifteen" in TEX
    labels = (ROOT / "figdata/industry" / HERE.name / "labels.csv").read_text().strip().splitlines()
    assert len(labels) - 1 == 26
